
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

    const result = await runPython(filename, ['summarize'], 5);

    if (!result.success) {
      return NextResponse.json({ success: false, error: result.error }, { status: 500 });
    }

    return NextResponse.json({
      success: true,
      totalChunks: result.total_chunks,
      chunkSummaries: result.chunk_summaries.map((chunk: any) => ({
        chunkId: chunk.chunk_id,
        totalChunks: chunk.total_chunks,
        zone: chunk.zone,
        position: chunk.position,
        summary: chunk.summary,
        isMiddle: chunk.is_middle,
      })),
      overallSummary: result.overall_summary,
      middleChunksCount: result.middle_chunks_count,
      latency: result.latency,
    });
  } catch (error: any) {
    console.error('Summarize error:', error);
    const message = error.killed ? 'Request timed out.' : 'Failed to summarize document';
    return NextResponse.json({ success: false, error: message }, { status: 500 });
  }
}