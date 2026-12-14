import { request } from 'http';
import { basename } from 'path';

const PYTHON_SERVER = 'http://127.0.0.1:8000/run';

/**
 * Sends the work to the Python server (api.py) and returns its JSON answer.
 *
 * This uses `http` instead of `fetch`, because fetch gives up after
 * 5 minutes and the benchmark can take longer.
 */
export function runPython(
  filename: string,
  args: string[],
  timeoutMinutes: number
): Promise<any> {
  const body = JSON.stringify({ filename: basename(filename), args });

  return new Promise((resolve, reject) => {
    const req = request(
      PYTHON_SERVER,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': Buffer.byteLength(body),
        },
        signal: AbortSignal.timeout(timeoutMinutes * 60 * 1000),
      },
      (res) => {
        let text = '';
        res.setEncoding('utf8');
        res.on('data', (piece) => (text += piece));
        res.on('error', reject);
        res.on('end', () => {
          try {
            if (res.statusCode !== 200) {
              throw new Error(`Python server error ${res.statusCode}: ${text}`);
            }
            resolve(JSON.parse(text));
          } catch (error) {
            reject(error);
          }
        });
      }
    );

    req.on('error', (error: any) => {
      // The API routes check `killed` to show a "timed out" message
      if (error.name === 'AbortError') error.killed = true;
      reject(error);
    });

    req.end(body);
  });
}