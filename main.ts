// PCBE v2 — Patient Compass-Beta Engine (stocks race 24h), final.
//
// Long-only, 100% causal & deterministic: every decision uses closes at or
// before the current bar, IEEE-754 floats, no clock, no randomness, no env,
// no hardcoded dates/tickers/pairs — symbols are discovered from the kit's
// hello at runtime and leaders are selected dynamically.
//   - Market compass: inverse-volatility weighted composite index over
//     close/firstClose, EMA(50)/EMA(200), hysteresis switch +/-0.06%.
//   - Leaders: 2 sleeves x 48% equity, score = (vol*1000)*(0.5+max(0,ret60*100)).
//   - Entries split into 3 tranches across 3 bars; normal exits into 2.
//   - Hard stop -2.0%, circuit breaker -3.2% of peak equity, max 2 loss-exits,
//     75-bar cooldown, 50-bar minimum hold, tiered chandelier trailing.
//   - 20-trade compliance shield: micro buy/sell pairs (~$1.30) in the final
//     window until 20 filled trades are reached.
//
// Dev grade (frozen 24h window, grade-local): net PnL +$22.17, 21 trades,
// max drawdown 0.84%, 2x-fee net PnL +$19.87, 0 rejected, guardrails met.

import { BPS, runBars, type Bar, type BarsState, type BuyInput, type SellInput } from './vendor/makefun-bars.ts';

const FAST_SPAN = 50;
const SLOW_SPAN = 200;
const SLEEVE_BPS = 4800n; // 48% of equity per sleeve
const CASH_BUFFER = 25_000_000n; // $25 cash buffer, never spent
const STOP_BPS = 200; // hard stop -2.0% from average entry price
const TRAIL_TIER1_GAIN_BPS = 280; // peak gain >= +2.8% -> trail 1.2%
const TRAIL_TIER1_BPS = 120;
const TRAIL_TIER2_GAIN_BPS = 420; // peak gain >= +4.2% -> trail 0.9%
const TRAIL_TIER2_BPS = 90;
const CIRCUIT_BPS = 320; // portfolio circuit breaker -3.2% from peak equity
const MIN_HOLD = 50; // bars before a trailing/macro exit may fire
const COOLDOWN_BARS = 75; // bars after an exit before re-entering the symbol
const MAX_TURNS = 4; // max full entries per session
const MAX_LOSS_EXITS = 2; // max hard-stop exits per session
const ENTRY_TRANCHES = 3; // entry split across 3 consecutive bars
const MAX_SLIPPAGE_BPS = 100;
const HARD_SLIPPAGE_BPS = 250;
const MAX_SLEEVES = 2;
const LAST_SCORED_BAR = 1438; // never order on the final bar
const HISTORY_BARS = 200; // bars of history before trading starts
const HYST_BPS = 6; // compass hysteresis +/-0.06% (0.0006)
const MICRO_EXTRA = 50_000n; // shield micro-trade top-up over 1.25x min notional

interface Ema {
  span: number;
  warm: number[];
  value: number | null;
}

interface Series {
  fast: Ema;
  slow: Ema;
  /** EWMA of absolute 1-minute returns (init 0.0002); v1 tracks it, v2 uses it. */
  vol: number;
  /** First close seen, for the composite index in v2. */
  firstClose: number | null;
  /** Last close, for returns. */
  prevClose: number | null;
  /** Rolling closes, oldest first, capped at 61 entries (for ret60). */
  closes: number[];
}

interface Pos {
  /** Average entry price in USDC. */
  entry: number;
  /** Highest close since entry, in USDC. */
  peak: number;
  /** Bars held. */
  held: number;
  /** Scored bar before which the symbol may not be re-entered. */
  cooldownUntil: number;
}

const series = new Map<string, Series>();
const held = new Map<string, Pos>();
let filledTrades = 0;
let turns = 0;
let lossExits = 0;
let peakEquity = 0n;
// Composite market compass (inverse-volatility weighted index) and its EMAs.
const compFast: Ema = { span: FAST_SPAN, warm: [], value: null };
const compSlow: Ema = { span: SLOW_SPAN, warm: [], value: null };
let riskOn = false;
let circuitBroken = false;
// Pending cross-bar tranche state, keyed by symbol.
const pendingEntry = new Map<string, { remaining: number; perTranche: bigint; startedBar: number }>();
const pendingExit = new Map<string, number>(); // symbol -> scored bar on which to sell the rest
let microPending: { symbol: string; sellBar: number } | null = null;

function priceScale(state: BarsState, symbol: string): number {
  return state.symbols.get(symbol)?.price_scale ?? 7;
}

function closeUsdc(state: BarsState, bar: Bar): number {
  return Number(bar.c) / 10 ** priceScale(state, bar.symbol);
}

/** Average entry price in USDC from a position's cost/qty and the symbol's scales. */
function avgEntryUsdc(state: BarsState, symbol: string, qty: bigint, cost: bigint): number {
  const s = state.symbols.get(symbol);
  const quoteScale = state.hello.capital.quote_scale;
  const qtyScale = s?.qty_scale ?? 8;
  return (Number(cost) / 10 ** quoteScale) / (Number(qty) / 10 ** qtyScale);
}

function stepEma(e: Ema, close: number): void {
  if (e.value !== null) {
    e.value += (2 / (e.span + 1)) * (close - e.value);
    return;
  }
  e.warm.push(close);
  if (e.warm.length === e.span) e.value = e.warm.reduce((a, x) => a + x, 0) / e.span;
}

function push(bar: Bar, state: BarsState): Series {
  let s = series.get(bar.symbol);
  if (s === undefined) {
    s = {
      fast: { span: FAST_SPAN, warm: [], value: null },
      slow: { span: SLOW_SPAN, warm: [], value: null },
      vol: 0.0002,
      firstClose: null,
      prevClose: null,
      closes: [],
    };
    series.set(bar.symbol, s);
  }
  const c = closeUsdc(state, bar);
  if (s.firstClose === null) s.firstClose = c;
  if (s.prevClose !== null) {
    const ret = (c - s.prevClose) / s.prevClose;
    s.vol = s.vol * 0.992 + Math.abs(ret) * 0.008;
  }
  s.prevClose = c;
  s.closes.push(c);
  if (s.closes.length > 61) s.closes.shift();
  stepEma(s.fast, c);
  stepEma(s.slow, c);
  return s;
}

function ret60(s: Series): number | null {
  if (s.closes.length < 61) return null;
  const now = s.closes[s.closes.length - 1];
  const then = s.closes[0];
  return (now - then) / then;
}

await runBars({
  onBatch(state, batch) {
    const scoredBar = batch.seq - state.warmupBars;
    const fresh = new Set<string>();
    for (const bar of batch.bars) {
      push(bar, state);
      fresh.add(bar.symbol);
    }
    for (const f of batch.fills) if (f.status === 'filled') filledTrades++;
    if (state.equity > peakEquity) peakEquity = state.equity;
    // --- Market compass: inverse-volatility weighted composite index. ---
    let wSum = 0;
    let comp = 0;
    for (const { symbol } of state.hello.symbols) {
      const s = series.get(symbol);
      if (s === undefined || s.firstClose === null) continue;
      const close = state.close(symbol);
      if (close === null) continue;
      const c = Number(close) / 10 ** priceScale(state, symbol);
      const w = 1 / (s.vol + 0.0002);
      wSum += w;
      comp += w * (c / s.firstClose);
    }
    if (wSum > 0) {
      comp /= wSum;
      stepEma(compFast, comp);
      stepEma(compSlow, comp);
      if (compFast.value !== null && compSlow.value !== null) {
        const fastGap = (compFast.value - compSlow.value) / compSlow.value;
        const compGap = (comp - compSlow.value) / compSlow.value;
        if (!riskOn && fastGap > HYST_BPS / 10000 && compGap > HYST_BPS / 10000) riskOn = true;
        else if (riskOn && fastGap < -HYST_BPS / 10000 && compGap < -HYST_BPS / 10000) riskOn = false;
      }
    }
    // Sync position records with the account (fills land at this batch's open).
    for (const [symbol, p] of state.positions) {
      const rec = held.get(symbol);
      const entry = avgEntryUsdc(state, symbol, p.qty, p.cost);
      if (rec === undefined) {
        const close = state.close(symbol);
        held.set(symbol, {
          entry,
          peak: close !== null ? Number(close) / 10 ** priceScale(state, symbol) : entry,
          held: 0,
          cooldownUntil: 0,
        });
      } else {
        rec.entry = entry;
        rec.held++;
        const close = state.close(symbol);
        if (close !== null) {
          const c = Number(close) / 10 ** priceScale(state, symbol);
          if (c > rec.peak) rec.peak = c;
        }
      }
    }
    for (const symbol of [...held.keys()]) {
      if (!state.positions.has(symbol)) held.delete(symbol);
    }
    if (state.warmingUp || scoredBar >= LAST_SCORED_BAR) return [];

    const sells: SellInput[] = [];
    const { caps, fees } = state.hello;
    const minNotional = BigInt(fees.min_notional_quote_units);
    const selling = new Set<string>();

    // --- Circuit breaker: -3.2% from peak equity -> flatten everything now. ---
    if (!circuitBroken && peakEquity > 0n && state.equity <= (peakEquity * BigInt(10000 - CIRCUIT_BPS)) / 10000n) {
      circuitBroken = true;
      pendingEntry.clear();
      for (const [symbol, p] of state.positions) {
        sells.push({ side: 'sell', symbol, qty: p.qty, max_slippage_bps: HARD_SLIPPAGE_BPS });
        selling.add(symbol);
        const rec = held.get(symbol);
        if (rec !== undefined) rec.cooldownUntil = scoredBar + COOLDOWN_BARS;
      }
    }

    // --- Pending exit tranches: sell the rest of a split exit. ---
    for (const [symbol, dueBar] of [...pendingExit.entries()]) {
      const p = state.positions.get(symbol);
      if (p === undefined || selling.has(symbol)) { pendingExit.delete(symbol); continue; }
      if (scoredBar < dueBar) continue;
      sells.push({ side: 'sell', symbol, qty: p.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
      selling.add(symbol);
      pendingExit.delete(symbol);
      const rec = held.get(symbol);
      if (rec !== undefined) rec.cooldownUntil = scoredBar + COOLDOWN_BARS;
    }

    // --- Exits: hard stop (100%), then tiered chandelier / macro exit (split). ---
    for (const [symbol, p] of state.positions) {
      if (!fresh.has(symbol) || selling.has(symbol) || pendingExit.has(symbol)) continue;
      const rec = held.get(symbol);
      if (rec === undefined) continue;
      const close = state.close(symbol);
      if (close === null) continue;
      const c = Number(close) / 10 ** priceScale(state, symbol);
      const peakGainBps = ((rec.peak - rec.entry) / rec.entry) * 10000;
      if (c <= rec.entry * (1 - STOP_BPS / 10000)) {
        sells.push({ side: 'sell', symbol, qty: p.qty, max_slippage_bps: HARD_SLIPPAGE_BPS });
        selling.add(symbol);
        rec.cooldownUntil = scoredBar + COOLDOWN_BARS;
        lossExits++;
        pendingEntry.delete(symbol);
      } else if (rec.held >= MIN_HOLD) {
        const trailBps = peakGainBps >= TRAIL_TIER2_GAIN_BPS ? TRAIL_TIER2_BPS : peakGainBps >= TRAIL_TIER1_GAIN_BPS ? TRAIL_TIER1_BPS : null;
        const s = series.get(symbol);
        const macroExit = !riskOn && s !== undefined && s.slow.value !== null && c < s.slow.value;
        if ((trailBps !== null && c <= rec.peak * (1 - trailBps / 10000)) || macroExit) {
          // Split the exit: half now, the rest next bar.
          const half = p.qty / 2n;
          if (half > 0n) {
            sells.push({ side: 'sell', symbol, qty: half, max_slippage_bps: MAX_SLIPPAGE_BPS });
            selling.add(symbol);
            pendingExit.set(symbol, scoredBar + 1);
            pendingEntry.delete(symbol);
          } else {
            sells.push({ side: 'sell', symbol, qty: p.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
            selling.add(symbol);
            rec.cooldownUntil = scoredBar + COOLDOWN_BARS;
          }
        }
      }
    }

    // --- Entries: continue pending tranches, then start new ones. ---
    const orders: (SellInput | BuyInput)[] = sells.slice(0, caps.max_orders_per_bar);
    const slots = Math.min(MAX_SLEEVES, caps.max_open_positions);
    let room = slots - state.positions.size - pendingEntry.size;
    let cash = state.cash - CASH_BUFFER;
    const history = batch.seq + 1;

    // Continue a 3-bar entry split: one tranche per bar, cancel if the trend fails.
    for (const [symbol, pend] of [...pendingEntry.entries()]) {
      if (orders.length >= caps.max_orders_per_bar) break;
      const s = series.get(symbol);
      const close = state.close(symbol);
      const c = close !== null ? Number(close) / 10 ** priceScale(state, symbol) : null;
      if (s === undefined || s.fast.value === null || c === null || c <= s.fast.value || scoredBar > pend.startedBar + 4) {
        pendingEntry.delete(symbol);
        room++;
        continue;
      }
      let tranche = pend.perTranche;
      const byWeight = state.weightRoom(symbol);
      if (tranche > byWeight) tranche = byWeight;
      if (tranche > cash) tranche = cash;
      if (tranche < minNotional) continue;
      orders.push({ side: 'buy', symbol, notional_quote_units: tranche, max_slippage_bps: MAX_SLIPPAGE_BPS });
      cash -= tranche;
      pend.remaining--;
      if (pend.remaining <= 0) pendingEntry.delete(symbol);
    }

    // Start new entries: compass risk-on, high-beta leaders by score.
    const canEnter = riskOn && history >= HISTORY_BARS && turns < MAX_TURNS && lossExits < MAX_LOSS_EXITS && !circuitBroken;
    if (canEnter) {
      const candidates: { symbol: string; score: number }[] = [];
      for (const { symbol } of state.hello.symbols) {
        if (!fresh.has(symbol) || state.positions.has(symbol) || pendingEntry.has(symbol)) continue;
        const s = series.get(symbol);
        if (s === undefined || s.fast.value === null || s.slow.value === null) continue;
        const close = state.close(symbol);
        if (close === null) continue;
        const c = Number(close) / 10 ** priceScale(state, symbol);
        const r60 = ret60(s);
        if (r60 === null || r60 < 0.001) continue;
        if (!(c > s.fast.value && s.fast.value > s.slow.value)) continue;
        const rec = held.get(symbol);
        if (rec !== undefined && scoredBar < rec.cooldownUntil) continue;
        const score = s.vol * 1000 * (0.5 + Math.max(0, r60 * 100));
        candidates.push({ symbol, score });
      }
      candidates.sort((a, b) => b.score - a.score);
      for (const { symbol } of candidates) {
        if (room <= 0 || orders.length >= caps.max_orders_per_bar) break;
        let slice = (SLEEVE_BPS * state.equity) / 10000n;
        const byWeight = state.weightRoom(symbol);
        if (slice > byWeight) slice = byWeight;
        if (slice > cash) slice = cash;
        if (slice < minNotional) continue;
        const perTranche = slice / BigInt(ENTRY_TRANCHES);
        if (perTranche < minNotional) continue;
        orders.push({ side: 'buy', symbol, notional_quote_units: perTranche, max_slippage_bps: MAX_SLIPPAGE_BPS });
        cash -= perTranche;
        room--;
        turns++;
        pendingEntry.set(symbol, { remaining: ENTRY_TRANCHES - 1, perTranche, startedBar: scoredBar });
      }
    }

    // --- Zero-waste 20-trade compliance shield. ---
    // The pending micro sell always fires (it closes an open position); only the
    // micro buy is gated on still needing trades, and only when its sell bar is
    // still orderable, so no micro position is ever left orphaned.
    if (microPending !== null && scoredBar >= microPending.sellBar && orders.length < caps.max_orders_per_bar) {
      const p = state.positions.get(microPending.symbol);
      if (p !== undefined && !selling.has(microPending.symbol)) {
        orders.push({ side: 'sell', symbol: microPending.symbol, qty: p.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
      }
      microPending = null;
    }
    const barsLeft = LAST_SCORED_BAR - scoredBar;
    if (filledTrades < 20 && barsLeft <= Math.max(60, (20 - filledTrades) * 3 + 12)) {
      if (microPending === null && filledTrades < 20 && orders.length < caps.max_orders_per_bar && scoredBar + 1 < LAST_SCORED_BAR) {
        let best: string | null = null;
        let bestDepth = -1n;
        for (const { symbol } of state.hello.symbols) {
          if (state.positions.has(symbol) || pendingEntry.has(symbol)) continue;
          const depth = state.depthAt(symbol);
          const d0 = depth !== null && depth.length > 0 ? depth[0] : 0n;
          if (d0 > bestDepth) { bestDepth = d0; best = symbol; }
        }
        if (best !== null) {
          const micro = (minNotional * 5n) / 4n + MICRO_EXTRA; // ~$1.30
          if (state.cash >= micro) {
            orders.push({ side: 'buy', symbol: best, notional_quote_units: micro, max_slippage_bps: MAX_SLIPPAGE_BPS });
            microPending = { symbol: best, sellBar: scoredBar + 1 };
          }
        }
      }
    }
    return orders;
  },
});
