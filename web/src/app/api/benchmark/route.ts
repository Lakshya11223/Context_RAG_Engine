

import { NextRequest, NextResponse } from 'next/server';
import { runPython } from '../runPython';

export async function POST(request: NextRequest) {
  try {
    const { filename } = await request.json();

    if (!filename) {
      return NextResponse.json(
        { success: false, error: 'Filename is required' },
        { status: 400 }
      );
    }

    const result = await runPython(filename, ['benchmark'], 10);

    if (result.error) {
      return NextResponse.json({ success: false, error: result.error }, { status: 500 });
    }

    // Python uses snake_case names, the website uses camelCase names
    return NextResponse.json({
      success: true,
      needleFact: result.needle_fact,
      testPositions: result.test_positions,
      results: result.results.map((r: any) => ({
        positionPercent: r.position_percent,
        positionZone: r.position_zone,
        baselineFound: r.baseline_found,
        baselineConfidence: r.baseline_confidence,
        paraFound: r.para_found,
        paraConfidence: r.para_confidence,
        recoverySuccess: r.recovery_success,
      })),
      summary: {
        baselineAccuracy: result.summary.baseline_accuracy,
        paraAccuracy: result.summary.para_accuracy,
        improvement: result.summary.improvement,
        deadZonePositions: result.summary.dead_zone_positions,
        deadZoneRecoveryRate: result.summary.dead_zone_recovery_rate,
      },
      totalLatency: result.total_latency,
    });
  } catch (error: any) {
    console.error('Benchmark error:', error);
    const message = error.killed ? 'Benchmark timed out.' : 'Failed to run benchmark';
    return NextResponse.json({ success: false, error: message }, { status: 500 });
  }
}
