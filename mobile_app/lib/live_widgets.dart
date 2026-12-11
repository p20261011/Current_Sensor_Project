import 'package:flutter/material.dart';
import 'package:fl_chart/fl_chart.dart';

/// Shared building blocks used by both the REPLAY view (live_state_page.dart,
/// walks a machine's saved baseline recording) and the LIVE view
/// (live_dashboard_page.dart, follows a real sensor's readings as they
/// arrive) -- kept in one place so both views look identical and a palette
/// change never has to be made twice.

/// Palette indexed by state_index -- state 0 (off) is red, state 1 (on) is
/// green, matching the physical red/green indicator lights. Remaining
/// entries only come into play for a future advanced mode with more than
/// 2 states.
const List<Color> palette = [
  Color(0xFFEF4444), // off -- red
  Color(0xFF22C55E), // on -- green
  Color(0xFFF59E0B),
  Color(0xFFF97316),
  Color(0xFF3B82F6),
  Color(0xFFA855F7),
  Color(0xFF14B8A6),
  Color(0xFF334155),
];

Color colorFor(int? stateIndex) =>
    stateIndex == null ? Colors.grey : palette[stateIndex % palette.length];

/// Color by what a state actually MEANS (off=red, idle=amber, on/load=green)
/// rather than by its raw position -- off/idle/load's "idle" sits at index 1
/// and "load" at index 2, but idle should read as amber/caution and load (the
/// state actually doing work) as green, same green a 2-state machine's "on"
/// already uses. Falls back to positional colorFor for any other label.
Color colorForLabel(String? label, int? fallbackIndex) {
  switch (label?.toLowerCase()) {
    case 'off':
      return palette[0];
    case 'idle':
      return palette[2];
    case 'on':
    case 'load':
    case 'normal':
      return palette[1];
    case 'load_1':
      return palette[4];
    case 'load_2':
      return palette[5];
    case 'load_3':
      return palette[1];
    case 'peak':
      return palette[0];
  }
  return colorFor(fallbackIndex);
}

class StateBadge extends StatelessWidget {
  final Map<String, dynamic> point;
  const StateBadge({super.key, required this.point});

  @override
  Widget build(BuildContext context) {
    final color = colorForLabel(point['state'] as String?, point['state_index'] as int?);
    final label = point['state'] as String? ?? '?';
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(24),
      decoration: BoxDecoration(color: color, borderRadius: BorderRadius.circular(12)),
      child: Column(
        children: [
          const Text('CURRENT STATE', style: TextStyle(color: Colors.white70, fontSize: 14)),
          const SizedBox(height: 4),
          Text(
            label,
            style: const TextStyle(color: Colors.white, fontSize: 32, fontWeight: FontWeight.bold),
          ),
        ],
      ),
    );
  }
}

class Metric extends StatelessWidget {
  final String label;
  final String value;
  const Metric({super.key, required this.label, required this.value});

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Text(label, style: Theme.of(context).textTheme.bodySmall),
        Text(value, style: Theme.of(context).textTheme.titleMedium),
      ],
    );
  }
}

/// A plain, un-shaded plot of the raw current reading over time -- the
/// "current signature" -- styled with a smooth curve and a soft gradient
/// fill. `playIdx` draws a vertical marker (the replay playhead); pass null
/// to omit it, which is what the live view does (there's no "playhead" on
/// a feed that's still arriving).
class SignatureChart extends StatelessWidget {
  final List points;
  final int? playIdx;
  const SignatureChart({super.key, required this.points, this.playIdx});

  @override
  Widget build(BuildContext context) {
    if (points.isEmpty) return const SizedBox.shrink();

    final spots = <FlSpot>[
      for (final p in points) FlSpot((p['index'] as int).toDouble(), (p['value'] as num).toDouble())
    ];

    final values = [for (final p in points) (p['value'] as num).toDouble()];
    final minY = values.reduce((a, b) => a < b ? a : b);
    final maxY = values.reduce((a, b) => a > b ? a : b);
    final pad = (maxY - minY) * 0.15 + 1e-6;

    final minX = (points.first['index'] as int).toDouble();
    final maxX = (points.last['index'] as int).toDouble();

    const signatureColor = Color(0xFF0E7C7B);

    return LineChart(
      LineChartData(
        minX: minX,
        maxX: maxX,
        minY: minY - pad,
        maxY: maxY + pad,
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
        borderData: FlBorderData(show: false),
        extraLinesData: playIdx == null
            ? const ExtraLinesData()
            : ExtraLinesData(
                verticalLines: [
                  VerticalLine(x: playIdx!.toDouble(), color: const Color(0xFF14213D), strokeWidth: 2),
                ],
              ),
        lineBarsData: [
          LineChartBarData(
            spots: spots,
            isCurved: true,
            curveSmoothness: 0.15,
            color: signatureColor,
            barWidth: 2.5,
            dotData: const FlDotData(show: false),
            belowBarData: BarAreaData(
              show: true,
              gradient: LinearGradient(
                begin: Alignment.topCenter,
                end: Alignment.bottomCenter,
                colors: [
                  signatureColor.withValues(alpha: 0.35),
                  signatureColor.withValues(alpha: 0.02),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Indicator lights, one per calibrated state (red off / green on for the
/// common 2-state machines; red off / amber idle / green load for 3-state
/// machines) -- like a physical control panel, generalised to however many
/// states this machine's calibration actually found instead of assuming
/// exactly off/on.
class StatusLights extends StatelessWidget {
  final List<String> labels;
  final int? stateIndex;
  const StatusLights({super.key, required this.labels, required this.stateIndex});

  @override
  Widget build(BuildContext context) {
    return Wrap(
      alignment: WrapAlignment.spaceEvenly,
      runSpacing: 16,
      children: [
        for (int i = 0; i < labels.length; i++)
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 12),
            child: _Light(
              label: labels[i].toUpperCase(),
              color: colorForLabel(labels[i], i),
              lit: stateIndex == i,
            ),
          ),
      ],
    );
  }
}

class _Light extends StatelessWidget {
  final String label;
  final Color color;
  final bool lit;
  const _Light({required this.label, required this.color, required this.lit});

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 56,
          height: 56,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: lit ? color : color.withValues(alpha: 0.12),
            border: Border.all(color: lit ? color : Colors.grey.shade300, width: 2),
            boxShadow: lit
                ? [BoxShadow(color: color.withValues(alpha: 0.55), blurRadius: 16, spreadRadius: 2)]
                : [],
          ),
        ),
        const SizedBox(height: 8),
        Text(
          label,
          style: TextStyle(
            fontWeight: FontWeight.bold,
            letterSpacing: 1.1,
            color: lit ? color : Colors.grey,
          ),
        ),
      ],
    );
  }
}

/// Total time spent in each state -- a stacked bar plus a per-state
/// readout, e.g. "off: 3m 20s (54%)" / "on: 2m 54s (46%)". Used both for a
/// whole recording's totals (replay view) and a running live-session total
/// (live view).
class DurationSummary extends StatelessWidget {
  final Map<String, dynamic> durations; // label -> total seconds
  const DurationSummary({super.key, required this.durations});

  static String format(double seconds) {
    final total = seconds.round();
    final h = total ~/ 3600;
    final m = (total % 3600) ~/ 60;
    final s = total % 60;
    if (h > 0) return '${h}h ${m}m ${s}s';
    if (m > 0) return '${m}m ${s}s';
    return '${s}s';
  }

  @override
  Widget build(BuildContext context) {
    // Map key order follows the backend's own ascending-by-current labels
    // order (off, idle, load, ...), so position == state_index, used as the
    // fallback for any label colorForLabel doesn't recognise by name.
    final entries = durations.entries.toList();
    final totalSec = entries.fold<double>(0, (sum, e) => sum + (e.value as num).toDouble());

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        if (totalSec > 0)
          ClipRRect(
            borderRadius: BorderRadius.circular(8),
            child: SizedBox(
              height: 14,
              child: Row(
                children: [
                  for (int i = 0; i < entries.length; i++)
                    Expanded(
                      flex: (((entries[i].value as num).toDouble() / totalSec) * 1000)
                          .round()
                          .clamp(1, 1000000),
                      child: Container(color: colorForLabel(entries[i].key, i)),
                    ),
                ],
              ),
            ),
          ),
        const SizedBox(height: 16),
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceAround,
          children: [
            for (int i = 0; i < entries.length; i++)
              _entryColumn(context, i, entries[i], totalSec),
          ],
        ),
      ],
    );
  }

  Widget _entryColumn(BuildContext context, int i, MapEntry<String, dynamic> e, double totalSec) {
    final value = (e.value as num).toDouble();
    return Column(
      children: [
        Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              width: 10,
              height: 10,
              decoration: BoxDecoration(color: colorForLabel(e.key, i), shape: BoxShape.circle),
            ),
            const SizedBox(width: 6),
            Text(
              e.key.toUpperCase(),
              style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 12, letterSpacing: 0.5),
            ),
          ],
        ),
        const SizedBox(height: 4),
        Text(format(value), style: Theme.of(context).textTheme.titleMedium),
        if (totalSec > 0)
          Text(
            '${((value / totalSec) * 100).toStringAsFixed(0)}%',
            style: TextStyle(color: Colors.grey.shade600, fontSize: 12),
          ),
      ],
    );
  }
}

/// A clean white card with a title, used to group each chart/indicator
/// section so the page reads as distinct panels instead of one dull block.
class SectionCard extends StatelessWidget {
  final String title;
  final Widget child;
  const SectionCard({super.key, required this.title, required this.child});

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.fromLTRB(16, 16, 16, 12),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(18),
        boxShadow: [
          BoxShadow(color: Colors.black.withValues(alpha: 0.05), blurRadius: 12, offset: const Offset(0, 4)),
        ],
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            title,
            style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 15, color: Color(0xFF14213D)),
          ),
          const SizedBox(height: 10),
          child,
        ],
      ),
    );
  }
}
