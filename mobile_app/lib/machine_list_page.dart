import 'package:flutter/material.dart';

import 'api_client.dart';
import 'daily_summary_page.dart';
import 'live_state_page.dart';
import 'live_widgets.dart';

class MachineListPage extends StatefulWidget {
  const MachineListPage({super.key});

  @override
  State<MachineListPage> createState() => _MachineListPageState();
}

class _MachineListPageState extends State<MachineListPage> {
  late Future<List<dynamic>> _machines;

  @override
  void initState() {
    super.initState();
    _machines = fetchMachines();
  }

  void _refresh() {
    setState(() {
      _machines = fetchMachines();
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Machines'),
        actions: [
          IconButton(
            icon: const Icon(Icons.calendar_month),
            tooltip: 'Daily summary',
            onPressed: () {
              Navigator.of(context).push(
                MaterialPageRoute(builder: (_) => const DailySummaryPage()),
              );
            },
          ),
        ],
      ),
      body: FutureBuilder<List<dynamic>>(
        future: _machines,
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
                final labels = List<String>.from(m['labels'] as List);
                final wellSeparated = m['well_separated'] as bool;
                final warning = m['warning'] as String?;
                final currentState = m['current_state'] as String?;
                final currentStateIndex = m['current_state_index'] as int?;
                final currentValue = m['current_value'] as num?;

                return Card(
                  child: ListTile(
                    leading: wellSeparated
                        ? Container(
                            width: 18,
                            height: 18,
                            decoration: BoxDecoration(
                              shape: BoxShape.circle,
                              color: colorForLabel(currentState, currentStateIndex),
                              boxShadow: [
                                BoxShadow(
                                  color: colorForLabel(currentState, currentStateIndex)
                                      .withValues(alpha: 0.55),
                                  blurRadius: 8,
                                  spreadRadius: 1,
                                ),
                              ],
                            ),
                          )
                        : const Icon(Icons.warning_amber_rounded, color: Colors.orange),
                    title: Text(m['label'] as String),
                    subtitle: Text(
                      wellSeparated
                          ? 'States: ${labels.join(', ')}'
                          : warning ?? 'States may not be reliable.',
                      maxLines: wellSeparated ? 1 : 3,
                      overflow: TextOverflow.ellipsis,
                      style: wellSeparated
                          ? null
                          : TextStyle(color: Colors.orange.shade800),
                    ),
                    trailing: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        if (wellSeparated && currentValue != null)
                          Padding(
                            padding: const EdgeInsets.only(right: 8),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.end,
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                Text(
                                  (currentState ?? '?').toUpperCase(),
                                  style: TextStyle(
                                    fontSize: 11,
                                    fontWeight: FontWeight.bold,
                                    color: colorForLabel(currentState, currentStateIndex),
                                  ),
                                ),
                                Text(
                                  '${currentValue.toStringAsFixed(2)} A',
                                  style: Theme.of(context).textTheme.bodySmall,
                                ),
                              ],
                            ),
                          ),
                        const Icon(Icons.chevron_right),
                      ],
                    ),
                    onTap: () {
                      Navigator.of(context).push(
                        MaterialPageRoute(
                          builder: (_) => LiveStatePage(
                            machineId: m['id'] as String,
                            machineLabel: m['label'] as String,
                          ),
                        ),
                      );
                    },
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
