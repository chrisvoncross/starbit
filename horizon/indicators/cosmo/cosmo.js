// Cosmo on the farm stream. Optimum is the hindsight entry and stop.
// Positionen and Tabelle follow Nordstern. The table content follows True Zero:
// fee 0 on the maker chain, leverage from the stop, bank 2000, risk 1 %, cap 150.

import { paintIdealBook } from '../nordstern/nordstern.js?v=truezero3';

const BANK = 2000;
const RISK = 0.01;
const MAX_LEV = 150;
const CLOSE_MS = 180_000;

function stamp(ms, lineTimes) {
    return lineTimes ? ms : Math.floor(ms / 1000);
}

function money(value) {
    const sign = value < 0 ? '-' : '';
    return `${sign}${Math.abs(value).toFixed(2).replace('.', ',')} $`;
}

function closeView(chart, lineTimes) {
    try {
        const range = chart.timeScale().getVisibleRange();
        if (!range) return false;
        const span = Number(range.to) - Number(range.from);
        return lineTimes ? span <= CLOSE_MS : span <= CLOSE_MS / 1000;
    } catch (e) {
        return false;
    }
}

export function tradesOf(marks, lineTimes) {
    const trades = [];
    for (const mark of marks || []) {
        if (mark.exit == null || mark.exit_at == null) continue;
        const entry = Number(mark.entry);
        const exit = Number(mark.exit);
        const stop = Number(mark.stop);
        if (!(entry > 0) || !(exit > 0) || entry === stop) continue;
        const high = !!mark.high;
        const move = high ? (entry - exit) / entry : (exit - entry) / entry;
        const stopDist = Math.abs(entry - stop);
        const stopFrac = stopDist / entry;
        const rewardDist = Math.abs(exit - entry);
        const rr = stopDist > 0 ? rewardDist / stopDist : 0;
        const needLev = stopFrac > 0 ? RISK / stopFrac : MAX_LEV;
        const lev = Math.min(needLev, MAX_LEV);
        const sized = BANK * lev;
        const riskDollars = sized * stopFrac;
        const gross = sized * move;
        const fee = 0;
        const net = gross - fee;
        trades.push({
            side: high ? 'short' : 'long',
            entryTime: stamp(mark.named_at, lineTimes),
            exitTime: stamp(mark.exit_at, lineTimes),
            entryPrice: entry,
            exitPrice: exit,
            stop,
            move,
            rr,
            lev,
            riskDollars,
            gross,
            fee,
            net,
            floor: stopDist,
            named_at: mark.named_at,
            at: mark.at,
            confirmed: mark.confirmed,
            high,
        });
    }
    return trades;
}

class CosmoRenderer {
    constructor(plugin) {
        this._plugin = plugin;
    }

    draw(target) {
        const plugin = this._plugin;
        if (!plugin._enabled || !plugin._chart || !plugin._series) return;
        target.useMediaCoordinateSpace((scope) => {
            const ctx = scope.context;
            const chart = plugin._chart;
            const series = plugin._series;
            const timeScale = chart.timeScale();
            const close = closeView(chart, plugin._lineTimes);
            if (plugin._optimum) {
                for (const mark of plugin._marks) {
                    const x0 = timeScale.timeToCoordinate(stamp(mark.named_at, plugin._lineTimes));
                    const x1 = timeScale.timeToCoordinate(stamp(mark.at, plugin._lineTimes));
                    const x2 = timeScale.timeToCoordinate(stamp(mark.confirmed, plugin._lineTimes));
                    const yEntry = series.priceToCoordinate(mark.entry);
                    const yStop = series.priceToCoordinate(mark.stop);
                    if (x0 == null || yEntry == null || yStop == null) continue;
                    const right = x2 != null ? x2 : x1;
                    if (right == null) continue;
                    const left = Math.min(x0, right);
                    const top = Math.min(yEntry, yStop);
                    ctx.fillStyle = 'rgba(239, 83, 80, 0.22)';
                    ctx.fillRect(left, top, Math.max(Math.abs(right - x0), 1), Math.max(Math.abs(yStop - yEntry), 1));
                    ctx.strokeStyle = '#ef5350';
                    ctx.lineWidth = 2;
                    ctx.beginPath();
                    ctx.moveTo(x0, yEntry);
                    ctx.lineTo(right, yEntry);
                    ctx.stroke();
                    ctx.strokeStyle = '#26a69a';
                    ctx.lineWidth = 1.5;
                    ctx.setLineDash([3, 4]);
                    ctx.beginPath();
                    ctx.moveTo(x0, yStop);
                    ctx.lineTo(right, yStop);
                    ctx.stroke();
                    ctx.setLineDash([]);
                    if (close && x1 != null) {
                        ctx.strokeStyle = '#ef5350';
                        ctx.lineWidth = 1;
                        ctx.beginPath();
                        ctx.moveTo(x0, yEntry - 6);
                        ctx.lineTo(x0, yEntry + 6);
                        ctx.stroke();
                        ctx.fillStyle = '#d1d4dc';
                        ctx.font = '11px sans-serif';
                        ctx.fillText('200 ms', x0 + 4, yEntry - 8);
                    }
                }
            }
            if (plugin._positions || plugin._table) {
                paintIdealBook(ctx, {
                    timeScale,
                    series,
                    trades: plugin._trades,
                    viewWidth: scope.mediaSize.width,
                    viewHeight: scope.mediaSize.height,
                    positions: plugin._positions,
                    line: plugin._positions,
                    lineColor: '#ef5350',
                    table: plugin._table,
                    title: 'Cosmo',
                    feeLine: 'Maker 0. Stop knapp jenseits. Nächster Gegen-Entry ist der Exit.',
                    anchor: 'left',
                    longColor: '#3ddc6a',
                    shortColor: '#ff8a65',
                    riskReward: true,
                });
            }
        });
    }
}

class CosmoPaneView {
    constructor(plugin) {
        this._plugin = plugin;
    }
    zOrder() {
        return 'top';
    }
    renderer() {
        return new CosmoRenderer(this._plugin);
    }
    update() {}
}

class CosmoPlugin {
    constructor() {
        this._marks = [];
        this._trades = [];
        this._enabled = false;
        this._optimum = true;
        this._positions = false;
        this._table = false;
        this._lineTimes = true;
        this._chart = null;
        this._series = null;
        this._requestUpdate = null;
        this._paneViews = [new CosmoPaneView(this)];
    }
    attached(param) {
        this._chart = param.chart;
        this._series = param.series;
        this._requestUpdate = param.requestUpdate;
    }
    detached() {
        this._chart = null;
        this._series = null;
        this._requestUpdate = null;
    }
    paneViews() {
        return this._paneViews;
    }
    updateAllViews() {
        this._paneViews.forEach((view) => view.update());
    }
    set(marks, enabled, layers, lineTimes) {
        this._marks = marks || [];
        this._enabled = !!enabled;
        this._optimum = !layers || layers.optimum !== false;
        this._positions = !!(layers && layers.positions);
        this._table = !!(layers && layers.table);
        this._lineTimes = !!lineTimes;
        this._trades = tradesOf(this._marks, this._lineTimes);
        if (this._requestUpdate) this._requestUpdate();
    }
}

const plugin = new CosmoPlugin();
let attachedSeries = null;
let rangeBound = false;

export function paintCosmo({ chart, series, marks, enabled, showOptimum = true, showPositions = false, showTable = false, lineTimes = true }) {
    if (attachedSeries && attachedSeries !== series) {
        try { attachedSeries.detachPrimitive(plugin); } catch (e) { /* already gone */ }
        attachedSeries = null;
    }
    if (series && attachedSeries !== series) {
        series.attachPrimitive(plugin);
        attachedSeries = series;
    }
    if (chart && !rangeBound) {
        rangeBound = true;
        chart.timeScale().subscribeVisibleTimeRangeChange(() => {
            if (plugin._requestUpdate) plugin._requestUpdate();
        });
    }
    plugin.set(marks, enabled, {
        optimum: showOptimum,
        positions: showPositions,
        table: showTable,
    }, lineTimes);
}
