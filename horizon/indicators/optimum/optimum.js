// Optimum entry and stop on the stream line.
// High: red sell at the peak, green stop just above.
// Low: red buy at the trough, green stop just below.
// The next opposite entry is the exit.

class OptimumRenderer {
    constructor(plugin) {
        this._plugin = plugin;
    }

    draw(target) {
        const plugin = this._plugin;
        if (!plugin._enabled || !plugin._chart || !plugin._series) return;
        const marks = plugin._marks;
        if (!marks.length) return;
        target.useMediaCoordinateSpace((scope) => {
            const ctx = scope.context;
            const timeScale = plugin._chart.timeScale();
            const series = plugin._series;
            for (const mark of marks) {
                const named = plugin._stamp(mark.named_at);
                const at = plugin._stamp(mark.at);
                const confirmed = plugin._stamp(mark.confirmed);
                const x0 = timeScale.timeToCoordinate(named);
                const x1 = timeScale.timeToCoordinate(at);
                const x2 = timeScale.timeToCoordinate(confirmed);
                const yEntry = series.priceToCoordinate(mark.entry);
                const yStop = series.priceToCoordinate(mark.stop);
                if (x0 == null || x1 == null || yEntry == null || yStop == null) continue;
                ctx.strokeStyle = '#ef5350';
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(x0, yEntry);
                ctx.lineTo(x1, yEntry);
                ctx.stroke();
                ctx.strokeStyle = '#26a69a';
                ctx.beginPath();
                ctx.moveTo(x0, yStop);
                ctx.lineTo(x2 == null ? x1 : x2, yStop);
                ctx.stroke();
                if (mark.exit != null && mark.exit_at != null) {
                    const xExit = timeScale.timeToCoordinate(plugin._stamp(mark.exit_at));
                    const yExit = series.priceToCoordinate(mark.exit);
                    if (xExit != null && yExit != null) {
                        ctx.strokeStyle = 'rgba(239, 83, 80, 0.7)';
                        ctx.lineWidth = 1;
                        ctx.beginPath();
                        ctx.moveTo(x1, yEntry);
                        ctx.lineTo(xExit, yExit);
                        ctx.stroke();
                    }
                }
            }
        });
    }
}

class OptimumPaneView {
    constructor(plugin) {
        this._plugin = plugin;
    }
    zOrder() {
        return 'top';
    }
    renderer() {
        return new OptimumRenderer(this._plugin);
    }
    update() {}
}

class OptimumPlugin {
    constructor() {
        this._marks = [];
        this._enabled = false;
        this._lineTimes = true;
        this._chart = null;
        this._series = null;
        this._requestUpdate = null;
        this._paneViews = [new OptimumPaneView(this)];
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
    _stamp(ms) {
        return this._lineTimes ? ms : Math.floor(ms / 1000);
    }
    set(marks, enabled, lineTimes) {
        this._marks = marks || [];
        this._enabled = !!enabled;
        this._lineTimes = !!lineTimes;
        if (this._requestUpdate) this._requestUpdate();
    }
}

const plugin = new OptimumPlugin();
let attachedSeries = null;

export function paintOptimum({ chart, series, marks, enabled, lineTimes }) {
    if (attachedSeries && attachedSeries !== series) {
        try { attachedSeries.detachPrimitive(plugin); } catch (e) { /* already gone */ }
        attachedSeries = null;
    }
    if (series && attachedSeries !== series) {
        series.attachPrimitive(plugin);
        attachedSeries = series;
    }
    plugin.set(marks, enabled, lineTimes);
}
