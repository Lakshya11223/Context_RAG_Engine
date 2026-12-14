
import { NextRequest, NextResponse } from 'next/server';
import { runPython } from '../runPython';

export async function POST(request: NextRequest) {
  try {
    const { question, filename } = await request.json();

    if (!question || !filename) {
      return NextResponse.json(
        { success: false, error: 'Question and filename are required' },
        { status: 400 }
      );
    }

    const result = await runPython(filename, ['compare', question], 5);

    if (result.error) {
      return NextResponse.json({ success: false, error: result.error }, { status: 500 });
    }

    return NextResponse.json({
      success: true,
      question: result.question,
      comparison: result.comparison,
      bestStrategy: result.best_strategy,
      totalLatency: result.total_latency,
    });
  } catch (error: any) {
    console.error('Compare error:', error);
    const message = error.killed ? 'Comparison timed out.' : 'Failed to compare strategies';
    return NextResponse.json({ success: false, error: message }, { status: 500 });
  }
}