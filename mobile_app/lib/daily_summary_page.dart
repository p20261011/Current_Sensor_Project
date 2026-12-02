import 'package:flutter/material.dart';

import 'api_client.dart';
import 'live_widgets.dart';

/// Combined, cross-machine view of time-in-state broken down by calendar
/// day -- every machine's own recording timestamps, bucketed by date (most
/// machines only have one real day of data; Milling spans 6, Wave
/// Soldering spans 3).
class DailySummaryPage extends StatefulWidget {
  const DailySummaryPage({super.key});

  @override
  State<DailySummaryPage> createState() => _DailySummaryPageState();
}

class _DailySummaryPageState extends State<DailySummaryPage> {
  late Future<List<dynamic>> _summary;

  @override
  void initState() {
    super.initState();
    _summary = fetchDailySummary();
  }

  void _refresh() {
    setState(() {
      _summary = fetchDailySummary();
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Daily Summary')),
      body: FutureBuilder<List<dynamic>>(
        future: _summary,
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

          final machines = snapshot.data!;
          if (machines.isEmpty) {
            return const Center(child: Text('No calibrated machines yet.'));
          }

          return RefreshIndicator(
            onRefresh: () async => _refresh(),
            child: ListView.builder(
              padding: const EdgeInsets.all(16),
              itemCount: machines.length,
              itemBuilder: (context, i) {
                final m = machines[i] as Map<String, dynamic>;
                final days = m['days'] as List;

                return SectionCard(
                  title: m['label'] as String,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      for (final d in days) ...[
                        Padding(
                          padding: const EdgeInsets.only(top: 12, bottom: 8),
                          child: Text(
                            (d as Map<String, dynamic>)['date'] as String,
                            style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 13),
                          ),
                        ),
                        DurationSummary(
                          durations: d['state_durations_sec'] as Map<String, dynamic>,
                        ),
                      ],
                    ],
                  ),
                );
              },
            ),
          );
        },
      ),
    );
  }
}
