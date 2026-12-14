
import { NextRequest, NextResponse } from 'next/server';
import { runPython } from '../runPython';

const STRATEGIES = ['para', 'baseline', 'reranking', 'map_reduce'];

export async function POST(request: NextRequest) {
  try {
    const { question, filename, strategy = 'para' } = await request.json();

    if (!question || !filename) {
      return NextResponse.json(
        { success: false, error: 'Question and filename are required' },
        { status: 400 }
      );
    }

    if (!STRATEGIES.includes(strategy)) {
      return NextResponse.json(
        { success: false, error: `Invalid strategy. Use one of: ${STRATEGIES.join(', ')}` },
        { status: 400 }
      );
    }

    const result = await runPython(filename, ['ask', question, strategy], 3);

    if (result.error) {
      return NextResponse.json({ success: false, error: result.error }, { status: 500 });
    }

    return NextResponse.json({
      success: true,
      answer: result.answer,
      sources: result.sources,
      confidence: result.confidence,
      strategyUsed: result.strategy_used,
      chunksProcessed: result.chunks_processed,
      latency: result.latency,
      strategyExplanation: result.strategy_explanation,
    });
  } catch (error: any) {
    console.error('Ask error:', error);
    const message = error.killed ? 'Request timed out.' : 'Failed to process question';
    return NextResponse.json({ success: false, error: message }, { status: 500 });
  }
}
