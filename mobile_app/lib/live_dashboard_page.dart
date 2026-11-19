import 'dart:async';

import 'package:flutter/material.dart';

import 'api_client.dart';
import 'live_widgets.dart';

/// Follows a REAL sensor's readings as they arrive (e.g. an ESP32 + CT
/// clamp POSTing to `/api/live/{machineId}/ingest`) -- unlike LiveStatePage,
/// this isn't replaying a saved recording: there's no play/pause/speed,
/// just whatever the hardware is reporting right now, polled from the
/// server every second.
class LiveDashboardPage extends StatefulWidget {
  final String machineId;
  final String machineLabel;

  const LiveDashboardPage({super.key, required this.machineId, required this.machineLabel});

  @override
  State<LiveDashboardPage> createState() => _LiveDashboardPageState();
}

class _LiveDashboardPageState extends State<LiveDashboardPage> {
  static const Duration _pollInterval = Duration(seconds: 1);

  Map<String, dynamic>? _data;
  String? _error;
  bool _resetting = false;
  Timer? _timer;

  @override
  void initState() {
    super.initState();
    _poll();
    _timer = Timer.periodic(_pollInterval, (_) => _poll());
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  Future<void> _poll() async {
    try {
      final data = await fetchLiveTail(widget.machineId, n: 300);
      if (!mounted) return;
      setState(() {
        _data = data;
        _error = null;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _error = '$e');
    }
  }

  Future<void> _reset() async {
    setState(() => _resetting = true);
    try {
      await resetLiveSession(widget.machineId);
      await _poll();
    } catch (e) {
      setState(() => _error = '$e');
    } finally {
      if (mounted) setState(() => _resetting = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('${widget.machineLabel} -- Live'),
        actions: [
          IconButton(
            tooltip: 'Reset session',
            icon: _resetting
                ? const SizedBox(
                    width: 20,
                    height: 20,
                    child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white),
                  )
                : const Icon(Icons.restart_alt),
            onPressed: _resetting ? null : _reset,
          ),
        ],
      ),
      body: _buildBody(),
    );
  }

  Widget _buildBody() {
    if (_data == null) {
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
                ElevatedButton(onPressed: _poll, child: const Text('Retry')),
              ],
            ),
          ),
        );
      }
      return const Center(child: CircularProgressIndicator());
    }

    final points = _data!['points'] as List;
    final hasReadings = _data!['has_readings'] as bool? ?? false;

    if (!hasReadings || points.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24.0),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              const Icon(Icons.sensors_off, size: 48, color: Colors.grey),
              const SizedBox(height: 12),
              const Text(
                'Waiting for the sensor\'s first reading...',
                textAlign: TextAlign.center,
                style: TextStyle(fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 8),
              Text(
                'Have the device POST to:\n'
                '<backend LAN IP>:8000/api/live/${widget.machineId}/ingest',
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
          ),
        ),
      );
    }

    final last = points.last as Map<String, dynamic>;

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        if (_error != null)
          Card(
            color: Colors.orange.shade50,
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Text(
                'Lost contact with the backend momentarily: $_error',
                style: TextStyle(color: Colors.orange.shade900),
              ),
            ),
          ),
        Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Container(
              width: 8,
              height: 8,
              decoration: const BoxDecoration(color: Colors.greenAccent, shape: BoxShape.circle),
            ),
            const SizedBox(width: 6),
            Text('LIVE', style: Theme.of(context).textTheme.labelLarge),
          ],
        ),
        const SizedBox(height: 12),
        StateBadge(point: last),
        const SizedBox(height: 12),
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceEvenly,
          children: [
            Metric(label: 'Reading', value: '${(last['value'] as num).toStringAsFixed(3)} A'),
            Metric(label: 'Readings so far', value: '${points.length}'),
            Metric(
              label: 'Confidence',
              value: last['confidence'] == null
                  ? 'n/a'
                  : (last['confidence'] as num).toStringAsFixed(2),
            ),
          ],
        ),
        if (last['is_anomaly'] == true)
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
          child: SizedBox(height: 200, child: SignatureChart(points: points)),
        ),
        const SizedBox(height: 16),
        SectionCard(
          title: 'Status',
          child: Padding(
            padding: const EdgeInsets.symmetric(vertical: 8),
            child: StatusLights(
              labels: List<String>.from(_data!['labels'] as List),
              stateIndex: last['state_index'] as int?,
            ),
          ),
        ),
        const SizedBox(height: 16),
        SectionCard(
          title: 'Session Duration',
          child: DurationSummary(
            durations: Map<String, dynamic>.from(_data!['state_durations_sec'] as Map),
          ),
        ),
      ],
    );
  }
}
