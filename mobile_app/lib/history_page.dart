import 'package:flutter/material.dart';
import 'package:fl_chart/fl_chart.dart';

import 'api_client.dart';

/// Full-dataset view: RMS current per 20s analysis window, across every
/// window ever logged (~1000), plotted by window sequence rather than wall
/// clock time — the dataset spans ~10 days with long idle gaps between
/// machining sessions, so a real-time x-axis would be mostly empty space.
class HistoryPage extends StatefulWidget {
  const HistoryPage({super.key});

  @override
  State<HistoryPage> createState() => _HistoryPageState();
}

class _HistoryPageState extends State<HistoryPage> {
  late Future<List<dynamic>> _states;

  @override
  void initState() {
    super.initState();
    _states = fetchMillingStates();
  }

  void _refresh() {
    setState(() {
      _states = fetchMillingStates();
    });
  }

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<List<dynamic>>(
      future: _states,
      builder: (context, snapshot) {
        if (snapshot.connectionState == ConnectionState.waiting) {
          return const Center(child: CircularProgressIndicator());
        }

        if (snapshot.hasError) {
          return Center(
            child: Padding(
              padding: const EdgeInsets.all(24.0),
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  const Icon(Icons.cloud_off, size: 48, color: Colors.redAccent),
                  const SizedBox(height: 12),
                  Text(
                    'Could not reach the backend.\n${snapshot.error}',
                    textAlign: TextAlign.center,
                  ),
                  const SizedBox(height: 16),
                  ElevatedButton(onPressed: _refresh, child: const Text('Retry')),
                ],
              ),
            ),
          );
        }

        final windows = snapshot.data!;
        if (windows.isEmpty) {
          return const Center(child: Text('No windows in the dataset.'));
        }

        final spots = <FlSpot>[
          for (var i = 0; i < windows.length; i++)
            FlSpot(i.toDouble(), (windows[i]['rms_i_avg'] as num).toDouble()),
        ];
        final firstTs = windows.first['centre'] as String;
        final lastTs = windows.last['centre'] as String;

        return RefreshIndicator(
          onRefresh: () async => _refresh(),
          child: ListView(
            padding: const EdgeInsets.all(16),
            children: [
              Text(
                'RMS current — ${windows.length} windows (20s each)\n$firstTs  →  $lastTs',
                style: Theme.of(context).textTheme.bodySmall,
              ),
              const SizedBox(height: 16),
              SizedBox(
                height: 300,
                child: LineChart(
                  LineChartData(
                    gridData: const FlGridData(show: true),
                    titlesData: const FlTitlesData(
                      leftTitles: AxisTitles(
                        sideTitles: SideTitles(showTitles: true, reservedSize: 44),
                      ),
                      bottomTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
                      topTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
                      rightTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
                    ),
                    borderData: FlBorderData(show: true),
                    lineBarsData: [
                      LineChartBarData(
                        spots: spots,
                        isCurved: false,
                        color: Colors.deepPurple,
                        barWidth: 1.5,
                        dotData: const FlDotData(show: false),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}
