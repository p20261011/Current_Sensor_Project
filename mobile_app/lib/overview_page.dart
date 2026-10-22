import 'package:flutter/material.dart';

import 'api_client.dart';

class OverviewPage extends StatefulWidget {
  const OverviewPage({super.key});

  @override
  State<OverviewPage> createState() => _OverviewPageState();
}

class _OverviewPageState extends State<OverviewPage> {
  late Future<Map<String, dynamic>> _overview;

  @override
  void initState() {
    super.initState();
    _overview = fetchMillingOverview();
  }

  void _refresh() {
    setState(() {
      _overview = fetchMillingOverview();
    });
  }

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<Map<String, dynamic>>(
      future: _overview,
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

        final data = snapshot.data!;
        final isValid = data['is_dataset_valid'] as bool;
        final validPct = data['valid_pct'];
        final latestState = data['latest_state'];
        final stateCounts = Map<String, dynamic>.from(data['state_counts'] as Map);

        return RefreshIndicator(
          onRefresh: () async => _refresh(),
          child: ListView(
            padding: const EdgeInsets.all(16),
            children: [
              Card(
                color: isValid ? Colors.green.shade50 : Colors.red.shade50,
                child: ListTile(
                  leading: Icon(
                    isValid ? Icons.check_circle : Icons.error,
                    color: isValid ? Colors.green : Colors.red,
                  ),
                  title: Text(isValid ? 'Dataset VALID' : 'Dataset INVALID'),
                  subtitle: Text('$validPct% of windows passed validation'),
                ),
              ),
              const SizedBox(height: 16),
              ListTile(
                title: const Text('Latest state'),
                trailing: Text(
                  '$latestState',
                  style: Theme.of(context).textTheme.titleLarge,
                ),
              ),
              const Divider(),
              const Padding(
                padding: EdgeInsets.symmetric(vertical: 8.0),
                child: Text('State counts', style: TextStyle(fontWeight: FontWeight.bold)),
              ),
              for (final entry in stateCounts.entries)
                ListTile(
                  title: Text(entry.key),
                  trailing: Text('${entry.value}'),
                ),
            ],
          ),
        );
      },
    );
  }
}
