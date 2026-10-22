import 'package:flutter/material.dart';
import 'package:fl_chart/fl_chart.dart';

import 'api_client.dart';

class TimeseriesPage extends StatefulWidget {
  const TimeseriesPage({super.key});

  @override
  State<TimeseriesPage> createState() => _TimeseriesPageState();
}

class _TimeseriesPageState extends State<TimeseriesPage> {
  late Future<List<dynamic>> _timeseries;

  @override
  void initState() {
    super.initState();
    _timeseries = fetchMillingTimeseries(minutes: 30);
  }

  void _refresh() {
    setState(() {
      _timeseries = fetchMillingTimeseries(minutes: 30);
    });
  }

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<List<dynamic>>(
      future: _timeseries,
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

        final samples = snapshot.data!;
        if (samples.isEmpty) {
          return const Center(child: Text('No data in this time range.'));
        }

        final spots = <FlSpot>[
          for (var i = 0; i < samples.length; i++)
            FlSpot(i.toDouble(), (samples[i]['i_avg'] as num).toDouble()),
        ];
        final firstTs = samples.first['timestamp'] as String;
        final lastTs = samples.last['timestamp'] as String;

        return RefreshIndicator(
          onRefresh: () async => _refresh(),
          child: ListView(
            padding: const EdgeInsets.all(16),
            children: [
              Text(
                'I_avg — ${samples.length} samples\n$firstTs  →  $lastTs',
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
                        barWidth: 2,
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
