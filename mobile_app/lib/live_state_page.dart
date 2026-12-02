import 'dart:async';

import 'package:flutter/material.dart';
import 'package:fl_chart/fl_chart.dart';

import 'api_client.dart';
import 'live_dashboard_page.dart';
import 'live_widgets.dart';

/// Replays a machine's own saved baseline recording through its
/// calibration, with play/pause/speed/jump controls -- the same thing
/// live_state_app.py does on the web, just over HTTP. For a machine with a
/// real sensor attached, see live_dashboard_page.dart instead (that one
/// follows actual incoming readings, with no playback controls).
class LiveStatePage extends StatefulWidget {
  final String machineId;
  final String machineLabel;

  const LiveStatePage({super.key, required this.machineId, required this.machineLabel});

  @override
  State<LiveStatePage> createState() => _LiveStatePageState();
}

class _LiveStatePageState extends State<LiveStatePage> {
  static const int _radius = 300;
  // Re-fetch once playback gets within this many windows of the buffer's edge.
  static const int _refetchMargin = 50;

  int _playIdx = 0;
  bool _playing = false;
  double _speed = 10; // steps/sec

  Map<String, dynamic>? _data; // latest server response
  int _bufferLo = 0;
  int _bufferHi = 0;
  bool _loading = true;
  String? _error;
  Timer? _timer;

  @override
  void initState() {
    super.initState();
    _fetch(0);
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  Future<void> _fetch(int center) async {
    setState(() => _loading = true);
    try {
      final data = await fetchLiveState(widget.machineId, center: center, radius: _radius);
      final points = data['points'] as List;
      setState(() {
        _data = data;
        _bufferLo = points.isEmpty ? center : (points.first as Map)['index'] as int;
        _bufferHi = points.isEmpty ? center : (points.last as Map)['index'] as int;
        _loading = false;
        _error = null;
      });
    } catch (e) {
      setState(() {
        _error = '$e';
        _loading = false;
      });
    }
  }

  Map<String, dynamic>? _pointAt(int idx) {
    final points = _data?['points'] as List?;
    if (points == null) return null;
    final offset = idx - _bufferLo;
    if (offset < 0 || offset >= points.length) return null;
    return points[offset] as Map<String, dynamic>;
  }

  void _maybeRefetch(int idx) {
    if (!_loading && (idx - _bufferLo < _refetchMargin || _bufferHi - idx < _refetchMargin)) {
      _fetch(idx);
    }
  }

  void _setPlayIdx(int idx) {
    final total = (_data?['total_windows'] as int?) ?? 1;
    idx = idx.clamp(0, total - 1);
    setState(() => _playIdx = idx);
    _maybeRefetch(idx);
  }

  void _startTimer() {
    _timer?.cancel();
    _timer = Timer.periodic(Duration(milliseconds: (1000 / _speed).round()), (_) {
      final total = (_data?['total_windows'] as int?) ?? 1;
      if (_playIdx >= total - 1) {
        setState(() => _playing = false);
        _timer?.cancel();
        return;
      }
      _setPlayIdx(_playIdx + 1);
    });
  }

  void _togglePlay() {
    setState(() => _playing = !_playing);
    if (_playing) {
      _startTimer();
    } else {
      _timer?.cancel();
    }
  }

  void _reset() {
    _timer?.cancel();
    setState(() => _playing = false);
    _setPlayIdx(0);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text(widget.machineLabel),
        actions: [
          IconButton(
            tooltip: 'Live sensor view',
            icon: const Icon(Icons.sensors),
            onPressed: () {
              Navigator.of(context).push(
                MaterialPageRoute(
                  builder: (_) => LiveDashboardPage(
                    machineId: widget.machineId,
                    machineLabel: widget.machineLabel,
                  ),
                ),
              );
            },
          ),
        ],
      ),
      body: _buildBody(),
    );
  }

  Widget _buildBody() {
    if (_error != null) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24.0),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              const Icon(Icons.cloud_off, size: 48, color: Colors.redAccent),
              const SizedBox(height: 12),
              Text('Could not reach the backend.\n$_error', textAlign: TextAlign.center),
              const SizedBox(height: 16),
              ElevatedButton(onPressed: () => _fetch(_playIdx), child: const Text('Retry')),
            ],
          ),
        ),
      );
    }
    if (_data == null) {
      return const Center(child: CircularProgressIndicator());
    }

    final total = _data!['total_windows'] as int;
    final debounceSec = (_data!['debounce_sec'] as num).toDouble();
    final warning = _data!['warning'] as String?;
    final cur = _pointAt(_playIdx);

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        if (warning != null)
          Card(
            color: Colors.orange.shade50,
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(Icons.warning_amber_rounded, color: Colors.orange),
                  const SizedBox(width: 8),
                  Expanded(child: Text(warning, style: TextStyle(color: Colors.orange.shade900))),
                ],
              ),
            ),
          ),
        Text(
          'Debounce: ${debounceSec.toStringAsFixed(1)}s '
          '(${debounceSec == 0 ? "no debounce -- every reading shown immediately" : "filtering out shorter state changes"})',
          style: Theme.of(context).textTheme.bodySmall,
        ),
        const SizedBox(height: 12),
        if (cur == null)
          const Center(child: CircularProgressIndicator())
        else ...[
          StateBadge(point: cur),
          const SizedBox(height: 12),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceEvenly,
            children: [
              Metric(label: 'Reading', value: '${(cur['value'] as num).toStringAsFixed(3)} A'),
              Metric(label: 'Window', value: '$_playIdx / ${total - 1}'),
              Metric(
                label: 'Confidence',
                value: cur['confidence'] == null
                    ? 'n/a'
                    : (cur['confidence'] as num).toStringAsFixed(2),
              ),
            ],
          ),
          if (cur['is_anomaly'] == true)
            Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Card(
                color: Colors.red.shade50,
                child: const Padding(
                  padding: EdgeInsets.all(12),
                  child: Text("Anomaly -- reading doesn't fit any calibrated state."),
                ),
              ),
            ),
          const SizedBox(height: 20),
          SectionCard(
            title: 'Current Signature',
            child: SizedBox(
              height: 200,
              child: SignatureChart(points: _data!['points'] as List, playIdx: _playIdx),
            ),
          ),
          const SizedBox(height: 16),
          SectionCard(
            title: 'Status',
            child: Padding(
              padding: const EdgeInsets.symmetric(vertical: 8),
              child: StatusLights(
                labels: List<String>.from(_data!['labels'] as List),
                stateIndex: cur['state_index'] as int?,
              ),
            ),
          ),
          const SizedBox(height: 16),
          SectionCard(
            title: 'State Timeline',
            child: SizedBox(
              height: 240,
              child: _Timeline(points: _data!['points'] as List, playIdx: _playIdx),
            ),
          ),
        ],
        const SizedBox(height: 16),
        Row(
          children: [
            IconButton(onPressed: _reset, icon: const Icon(Icons.replay)),
            IconButton(
              onPressed: _togglePlay,
              icon: Icon(_playing ? Icons.pause_circle : Icons.play_circle, size: 36),
            ),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text('Speed: ${_speed.round()} steps/sec'),
                  Slider(
                    min: 1,
                    max: 50,
                    value: _speed,
                    onChanged: (v) {
                      setState(() => _speed = v);
                      if (_playing) _startTimer();
                    },
                  ),
                ],
              ),
            ),
          ],
        ),
        Text('Jump to window'),
        Slider(
          min: 0,
          max: (total - 1).toDouble(),
          value: _playIdx.toDouble().clamp(0, (total - 1).toDouble()),
          onChanged: _playing ? null : (v) => _setPlayIdx(v.round()),
        ),
        const SizedBox(height: 20),
        SectionCard(
          title: 'Total Duration',
          child: DurationSummary(
            durations: Map<String, dynamic>.from(_data!['state_durations_sec'] as Map),
          ),
        ),
      ],
    );
  }
}

/// State-shaded replay timeline: the raw current trace with vertical bands
/// coloring each contiguous run of the same confirmed state.
class _Timeline extends StatelessWidget {
  final List points;
  final int playIdx;
  const _Timeline({required this.points, required this.playIdx});

  @override
  Widget build(BuildContext context) {
    if (points.isEmpty) return const SizedBox.shrink();

    final spots = <FlSpot>[
      for (final p in points) FlSpot((p['index'] as int).toDouble(), (p['value'] as num).toDouble())
    ];

    final bands = <VerticalRangeAnnotation>[];
    int runStart = 0;
    for (int i = 1; i <= points.length; i++) {
      final changed = i == points.length ||
          (points[i] as Map)['state_index'] != (points[runStart] as Map)['state_index'];
      if (changed) {
        final x1 = (points[runStart]['index'] as int).toDouble() - 0.5;
        final x2 = (points[i - 1]['index'] as int).toDouble() + 0.5;
        final color = colorForLabel(
          points[runStart]['state'] as String?,
          points[runStart]['state_index'] as int?,
        );
        bands.add(VerticalRangeAnnotation(x1: x1, x2: x2, color: color.withValues(alpha: 0.22)));
        runStart = i;
      }
    }

    final minX = (points.first['index'] as int).toDouble();
    final maxX = (points.last['index'] as int).toDouble();

    return LineChart(
      LineChartData(
        minX: minX,
        maxX: maxX,
        gridData: FlGridData(
          show: true,
          drawVerticalLine: false,
          getDrawingHorizontalLine: (_) => const FlLine(color: Color(0xFFE3E8E6), strokeWidth: 1),
        ),
        titlesData: FlTitlesData(
          leftTitles: AxisTitles(
            sideTitles: SideTitles(
              showTitles: true,
              reservedSize: 44,
              getTitlesWidget: (v, meta) => Text(
                v.toStringAsFixed(2),
                style: const TextStyle(fontSize: 10, color: Color(0xFF6A7179)),
              ),
            ),
          ),
          bottomTitles: AxisTitles(sideTitles: SideTitles(showTitles: true, reservedSize: 24)),
          topTitles: const AxisTitles(sideTitles: SideTitles(showTitles: false)),
          rightTitles: const AxisTitles(sideTitles: SideTitles(showTitles: false)),
        ),
        borderData: FlBorderData(
          show: true,
          border: const Border(bottom: BorderSide(color: Color(0xFFE3E8E6))),
        ),
        rangeAnnotations: RangeAnnotations(verticalRangeAnnotations: bands),
        extraLinesData: ExtraLinesData(
          verticalLines: [
            VerticalLine(x: playIdx.toDouble(), color: const Color(0xFF14213D), strokeWidth: 2),
          ],
        ),
        lineBarsData: [
          LineChartBarData(
            spots: spots,
            isCurved: false,
            color: const Color(0xFF14213D),
            barWidth: 2,
            dotData: const FlDotData(show: false),
          ),
        ],
      ),
    );
  }
}
