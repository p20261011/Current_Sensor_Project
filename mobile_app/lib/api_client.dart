import 'dart:convert';

import 'package:http/http.dart' as http;

/// Android emulator's special alias for the host machine's own localhost.
/// (A physical phone would instead need the host machine's real LAN IP here.)
const String apiBaseUrl = 'http://10.0.2.2:8000';

Future<Map<String, dynamic>> fetchMillingOverview() async {
  final response = await http.get(Uri.parse('$apiBaseUrl/api/milling/overview'));
  if (response.statusCode != 200) {
    throw Exception('Server returned ${response.statusCode}');
  }
  return jsonDecode(response.body) as Map<String, dynamic>;
}

Future<List<dynamic>> fetchMillingTimeseries({int minutes = 30}) async {
  final response = await http.get(
    Uri.parse('$apiBaseUrl/api/milling/timeseries?minutes=$minutes'),
  );
  if (response.statusCode != 200) {
    throw Exception('Server returned ${response.statusCode}');
  }
  return jsonDecode(response.body) as List<dynamic>;
}

/// One entry per 20s analysis window across the ENTIRE dataset (not just a
/// recent slice) — ~1000 windows, small enough to fetch and plot in full.
Future<List<dynamic>> fetchMillingStates() async {
  final response = await http.get(Uri.parse('$apiBaseUrl/api/milling/states'));
  if (response.statusCode != 200) {
    throw Exception('Server returned ${response.statusCode}');
  }
  return jsonDecode(response.body) as List<dynamic>;
}
