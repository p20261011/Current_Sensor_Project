import 'dart:convert';

import 'package:http/http.dart' as http;

/// Android emulator's special alias for the host machine's own localhost.
/// (A physical phone would instead need the host machine's real LAN IP here.)
const String apiBaseUrl = 'http://10.0.2.2:8000';

/// One entry per calibrated machine: id, display label, confirmed state
/// labels, and a warning string (non-null when the calibration's states
/// aren't fully trustworthy, e.g. Wave Soldering's missing off state).
Future<List<dynamic>> fetchMachines() async {
  final response = await http.get(Uri.parse('$apiBaseUrl/api/machines'));
  if (response.statusCode != 200) {
    throw Exception('Server returned ${response.statusCode}');
  }
  return jsonDecode(response.body) as List<dynamic>;
}

/// A window of classified readings centered on `center`, `radius` windows
/// either side -- mirrors live_state_app.py's own `plot_window` slicing, so
/// a phone never has to download a whole machine's full history at once.
Future<Map<String, dynamic>> fetchLiveState(
  String machineId, {
  required int center,
  int radius = 300,
}) async {
  final response = await http.get(
    Uri.parse('$apiBaseUrl/api/machines/$machineId/live_state?center=$center&radius=$radius'),
  );
  if (response.statusCode != 200) {
    throw Exception('Server returned ${response.statusCode}');
  }
  return jsonDecode(response.body) as Map<String, dynamic>;
}

/// The most recent `n` LIVE readings a real sensor has POSTed to
/// `/api/live/{machineId}/ingest`, plus the running total duration per state.
Future<Map<String, dynamic>> fetchLiveTail(String machineId, {int n = 300}) async {
  final response = await http.get(
    Uri.parse('$apiBaseUrl/api/live/$machineId/tail?n=$n'),
  );
  if (response.statusCode != 200) {
    throw Exception('Server returned ${response.statusCode}');
  }
  return jsonDecode(response.body) as Map<String, dynamic>;
}

/// Every calibrated machine's time-in-state broken down by calendar day --
/// feeds the combined, cross-machine Daily Summary page.
Future<List<dynamic>> fetchDailySummary() async {
  final response = await http.get(Uri.parse('$apiBaseUrl/api/daily_summary'));
  if (response.statusCode != 200) {
    throw Exception('Server returned ${response.statusCode}');
  }
  return jsonDecode(response.body) as List<dynamic>;
}

/// Clears a machine's live session (history, duration totals, debounce
/// state) so a fresh demo run starts from zero.
Future<void> resetLiveSession(String machineId) async {
  final response = await http.post(Uri.parse('$apiBaseUrl/api/live/$machineId/reset'));
  if (response.statusCode != 200) {
    throw Exception('Server returned ${response.statusCode}');
  }
}
