import 'package:flutter/material.dart';

import 'api_client.dart';
import 'live_state_page.dart';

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
      appBar: AppBar(title: const Text('Machines')),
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

                return Card(
                  child: ListTile(
                    leading: Icon(
                      wellSeparated ? Icons.check_circle_outline : Icons.warning_amber_rounded,
                      color: wellSeparated ? Colors.green : Colors.orange,
                    ),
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
                    trailing: const Icon(Icons.chevron_right),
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
