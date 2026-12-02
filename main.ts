import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const EMPTY = 1;
const FILLED = 2;
const SOLVED = 0;
const FIXED = 1;
const CONTRADICTION = 2;
const EXHAUSTED = 3;
type Status = 0 | 1 | 2 | 3;
type Line = { cells: Int32Array; clue: number[]; cost: number };
type State = { grid: Uint8Array; counts: Uint32Array; unknown: number };

class Budget {
  left = 0;
  used = 0;

  take(cost: number): boolean {
    if (cost > this.left) return false;
    this.left -= cost;
    this.used += cost;
    return true;
  }
}

class LineDP {
  prefix = new Uint32Array(72 * 72);
  viable = new Uint8Array(72 * 72);
  emptyPrefix = new Uint8Array(72);
  white = new Uint8Array(72);
  black = new Int16Array(72);
  input = new Uint8Array(72);
  forced = new Uint8Array(72);

  solve(grid: Uint8Array, cells: Int32Array, clue: number[]): number {
    const n = cells.length;
    const stride = n + 1;
    const end = clue.length * stride + n;
    const { prefix, viable, emptyPrefix, white, black, input, forced } = this;
    white.fill(0, 0, n);
    black.fill(0, 0, stride);
    viable.fill(0, 0, end + 1);
    prefix[0] = 1;
    for (let x = 0; x < n; x++) {
      const value = grid[cells[x]];
      input[x] = value;
      emptyPrefix[x + 1] = emptyPrefix[x] + Number(value === EMPTY);
      prefix[x + 1] = value === FILLED ? 0 : prefix[x];
    }

    // A block edge consumes its preceding separator for every block after the first.
    for (let k = 0; k < clue.length; k++) {
      const prev = k * stride;
      const row = prev + stride;
      const length = clue[k];
      const separator = Number(k > 0);
      prefix.fill(0, row, row + length + separator);
      for (let x = length + separator; x <= n; x++) {
        const start = x - length;
        const skip = input[x - 1] === FILLED ? 0 : prefix[row + x - 1];
        const block = emptyPrefix[x] === emptyPrefix[start] && (!separator || input[start - 1] !== FILLED)
          ? prefix[prev + start - separator] : 0;
        const count = skip + block;
        prefix[row + x] = count > 65535 ? 65535 : count;
      }
    }
    const count = prefix[end];
    if (count === 0) return 0;
    viable[end] = 1;
    for (let k = clue.length; k >= 0; k--) {
      const row = k * stride;
      const length = clue[k - 1];
      const separator = Number(k > 1);
      for (let x = n; x > 0; x--) {
        if (!viable[row + x]) continue;
        if (input[x - 1] !== FILLED && prefix[row + x - 1]) {
          viable[row + x - 1] = 1;
          white[x - 1] = 1;
        }
        const start = x - length;
        if (k && start >= separator && emptyPrefix[x] === emptyPrefix[start] &&
            (!separator || input[start - 1] !== FILLED) && prefix[row - stride + start - separator]) {
          viable[row - stride + start - separator] = 1;
          if (separator) white[start - 1] = 1;
          black[start]++;
          black[x]--;
        }
      }
    }
    let cover = 0;
    for (let x = 0; x < n; x++) {
      cover += black[x];
      forced[x] = white[x] ? (cover ? 0 : EMPTY) : FILLED;
    }
    return count;
  }
}

// Entries are keyed by the line ID and all two-bit cell values. Hash collisions are misses.
class LineCache {
  entries = new Uint32Array(16384 * 12);
  key = new Uint32Array(5);
  slot = 0;

  lookup(id: number, grid: Uint8Array, cells: Int32Array): number {
    const { key, entries } = this;
    key.fill(0);
    for (let x = 0; x < cells.length; x++) key[x >> 4] |= grid[cells[x]] << ((x & 15) * 2);
    let hash = id + 1;
    for (const word of key) hash = Math.imul(hash ^ word, 0x9e3779b1) ^ (hash >>> 16);
    this.slot = ((hash ^ (hash >>> 16)) & 16383) * 12;
    const slot = this.slot;
    if (entries[slot] !== id + 1) return -1;
    for (let i = 0; i < 5; i++) if (entries[slot + 2 + i] !== key[i]) return -1;
    return entries[slot + 1];
  }

  remember(id: number, count: number, dp: LineDP, length: number): void {
    const { entries, slot, key } = this;
    entries[slot] = id + 1;
    entries[slot + 1] = count;
    entries.set(key, slot + 2);
    entries.fill(0, slot + 7, slot + 12);
    if (!count) return;
    for (let x = 0; x < length; x++) {
      if (dp.input[x] === 0) entries[slot + 7 + (x >> 4)] |= dp.forced[x] << ((x & 15) * 2);
    }
  }

  read(x: number): number {
    return (this.entries[this.slot + 7 + (x >> 4)] >>> ((x & 15) * 2)) & 3;
  }
}

class Puzzle {
  width: number;
  height: number;
  size: number;
  lines: Line[];
  rows: Uint8Array;
  cols: Uint8Array;
  dp = new LineDP();
  cache = new LineCache();
  queue: Int32Array;
  queued: Uint8Array;

  constructor(text: string) {
    const lines = text.trim().split('\n');
    const [width, height] = lines[0].trim().split(/\s+/).map(Number);
    this.width = width;
    this.height = height;
    this.size = width * height;
    this.rows = new Uint8Array(this.size);
    this.cols = new Uint8Array(this.size);
    for (let cell = 0; cell < this.size; cell++) {
      this.rows[cell] = Math.floor(cell / width);
      this.cols[cell] = height + cell % width;
    }
    this.lines = Array.from({ length: width + height }, (_, id) => {
      const row = id < height;
      const length = row ? width : height;
      const cells = Int32Array.from({ length }, (_, x) => row ? id * width + x : x * width + id - height);
      const clue = lines[id + 1].trim().split(/\s+/).map(Number).filter(Boolean);
      return { cells, clue, cost: 32 + (length + 1) * (8 + 2 * clue.length) };
    });
    this.queue = new Int32Array(this.lines.length);
    this.queued = new Uint8Array(this.lines.length);
  }

  propagate(state: State, budget: Budget, changed?: number[]): Status {
    const { queue, queued, lines, rows, cols, dp, cache } = this;
    if (!budget.take(2 * lines.length + (changed?.length ?? 0) * 2)) return EXHAUSTED;
    queued.fill(0);
    let head = 0;
    let tail = 0;
    const push = (id: number) => {
      if (queued[id]) return;
      queued[id] = 1;
      queue[tail % queue.length] = id;
      tail++;
    };
    if (changed) {
      for (const cell of changed) {
        push(rows[cell]);
        push(cols[cell]);
      }
    } else {
      for (let id = 0; id < lines.length; id++) push(id);
    }
    while (head < tail) {
      const id = queue[head % queue.length];
      const { cells, clue, cost } = lines[id];
      if (!budget.take(48 + 5 * cells.length)) return EXHAUSTED;
      let count = cache.lookup(id, state.grid, cells);
      const hit = count >= 0;
      if (!hit) {
        if (!budget.take(cost)) return EXHAUSTED;
        count = dp.solve(state.grid, cells, clue);
        cache.remember(id, count, dp, cells.length);
      }
      head++;
      queued[id] = 0;
      if (!count) return CONTRADICTION;
      state.counts[id] = count;
      for (let x = 0; x < cells.length; x++) {
        const cell = cells[x];
        const value = hit ? cache.read(x) : dp.forced[x];
        if (value && !state.grid[cell]) {
          state.grid[cell] = value;
          state.unknown--;
          push(id < this.height ? cols[cell] : rows[cell]);
        }
      }
    }
    return state.unknown === 0 ? SOLVED : FIXED;
  }
}

type Choice = { cell: number; value: number; rank: number };
type Frame = {
  state: State;
  stage: number;
  pending?: number[];
  candidates?: Choice[];
  cursor: number;
  round: number;
  touched?: Uint8Array;
  best?: Choice;
  tried: number;
};

class Search {
  puzzle: Puzzle;
  budget: Budget;
  stack: Frame[] = [];
  solution?: Uint8Array;

  constructor(puzzle: Puzzle, budget: Budget) {
    this.puzzle = puzzle;
    this.budget = budget;
    this.stack.push(this.frame({
      grid: new Uint8Array(puzzle.size),
      counts: new Uint32Array(puzzle.lines.length),
      unknown: puzzle.size,
    }));
  }

  frame(state: State, pending?: number[]): Frame {
    return { state, pending, stage: 0, cursor: 0, round: 0, tried: 0 };
  }

  fork(state: State, cell: number, value: number): State {
    const grid = state.grid.slice();
    grid[cell] = value;
    return { grid, counts: state.counts.slice(), unknown: state.unknown - 1 };
  }

  candidates(state: State, limit: number, touched?: Uint8Array): Choice[] | undefined {
    const { size, rows, cols, width, lines } = this.puzzle;
    if (!this.budget.take(size * (limit > 1 ? 34 : 8) + lines.length * 2)) return;
    const picks: Choice[] = [];
    let best: Choice | undefined;
    for (let cell = 0; cell < size; cell++) {
      if (state.grid[cell]) continue;
      const rank = state.counts[rows[cell]] * state.counts[cols[cell]];
      let adjacent = 0;
      if (cell >= width) adjacent += Number(state.grid[cell - width] !== 0);
      if (cell + width < size) adjacent += Number(state.grid[cell + width] !== 0);
      if (cell % width) adjacent += Number(state.grid[cell - 1] !== 0);
      if (cell % width + 1 < width) adjacent += Number(state.grid[cell + 1] !== 0);
      const near = touched && (touched[rows[cell]] || touched[cols[cell]]);
      const score = rank * 5 + 4 - adjacent + (touched && !near ? 2 ** 35 : 0);
      if (limit > 1) picks.push({ cell, value: FILLED, rank: score });
      else if (!best || score < best.rank) best = { cell, value: FILLED, rank: score };
    }
    if (limit === 1) return best ? [best] : [];
    picks.sort((a, b) => a.rank - b.rank || a.cell - b.cell);
    const use = new Uint8Array(lines.length);
    const selected: Choice[] = [];
    for (const choice of picks) {
      const r = rows[choice.cell], c = cols[choice.cell];
      if (use[r] >= 3 || use[c] >= 3) continue;
      use[r]++;
      use[c]++;
      selected.push(choice);
      if (selected.length === limit) return selected;
    }
    return selected;
  }

  probe(frame: Frame, choice: Choice): Status {
    const { puzzle, budget } = this;
    const parent = frame.state;
    const start = budget.used;
    if (!budget.take(puzzle.size * 5 + puzzle.lines.length * 3 + 32)) return EXHAUSTED;
    const black = this.fork(parent, choice.cell, FILLED);
    const a = puzzle.propagate(black, budget, [choice.cell]);
    if (a === EXHAUSTED) return a;
    if (a === SOLVED) return this.accept(black);
    const white = this.fork(parent, choice.cell, EMPTY);
    const b = puzzle.propagate(white, budget, [choice.cell]);
    if (b === EXHAUSTED) return b;
    if (b === SOLVED) return this.accept(white);
    if (a === CONTRADICTION && b === CONTRADICTION) return CONTRADICTION;
    const changed: number[] = [];
    if (a === CONTRADICTION || b === CONTRADICTION) {
      const survivor = a === CONTRADICTION ? white : black;
      for (let i = 0; i < puzzle.size; i++) {
        if (!parent.grid[i] && survivor.grid[i]) changed.push(i);
      }
      frame.state = survivor;
    } else {
      for (let i = 0; i < puzzle.size; i++) {
        if (!parent.grid[i] && black.grid[i] && black.grid[i] === white.grid[i]) changed.push(i);
      }
      if (changed.length) {
        if (!budget.take(puzzle.size + puzzle.lines.length + changed.length)) return EXHAUSTED;
        const merged = { grid: parent.grid.slice(), counts: parent.counts.slice(), unknown: parent.unknown - changed.length };
        for (const i of changed) merged.grid[i] = black.grid[i];
        const status = puzzle.propagate(merged, budget, changed);
        if (status === SOLVED) return this.accept(merged);
        if (status !== FIXED) return status;
        frame.state = merged;
      } else {
        const impact = parent.unknown - Math.max(black.unknown, white.unknown);
        choice.rank = -Math.floor(1024 * impact / (1 + Math.floor((budget.used - start) / 256)));
        choice.value = black.unknown <= white.unknown ? FILLED : EMPTY;
        const best = frame.best;
        if (!best || choice.rank < best.rank || (choice.rank === best.rank && choice.cell < best.cell)) {
          frame.best = choice;
        }
      }
    }
    if (changed.length && this.stack.length === 1 && frame.round === 0) {
      frame.touched ??= new Uint8Array(puzzle.lines.length);
      for (const i of changed) {
        frame.touched[puzzle.rows[i]] = 1;
        frame.touched[puzzle.cols[i]] = 1;
      }
    }
    return FIXED;
  }

  accept(state: State): Status {
    this.solution = state.grid;
    return SOLVED;
  }

  run(limit: number): Status {
    const { puzzle, budget, stack } = this;
    budget.left = limit;
    while (stack.length) {
      if (!budget.take(16)) return EXHAUSTED;
      const frame = stack[stack.length - 1];
      if (frame.stage === 0) {
        if (!budget.take(puzzle.size + puzzle.lines.length)) return EXHAUSTED;
        const state = { grid: frame.state.grid.slice(), counts: frame.state.counts.slice(), unknown: frame.state.unknown };
        const status = puzzle.propagate(state, budget, frame.pending);
        if (status === SOLVED) return this.accept(state);
        if (status === EXHAUSTED) return status;
        if (status === CONTRADICTION) {
          stack.pop();
          continue;
        }
        frame.state = state;
        frame.stage = 1;
      }
      if (frame.stage === 1 && stack.length <= 3) {
        const rounds = stack.length === 1 ? 2 : 1;
        if (frame.round < rounds) {
          if (!frame.candidates) {
            frame.candidates = this.candidates(frame.state, stack.length === 1 ? 64 : 8, frame.touched);
            if (!frame.candidates) return EXHAUSTED;
          }
          while (frame.cursor < frame.candidates.length) {
            if (!budget.take(8)) return EXHAUSTED;
            const choice = frame.candidates[frame.cursor];
            if (!frame.state.grid[choice.cell]) {
              const status = this.probe(frame, choice);
              if (status === EXHAUSTED || status === SOLVED) return status;
              if (status === CONTRADICTION) {
                stack.pop();
                break;
              }
            }
            frame.cursor++;
          }
          if (stack[stack.length - 1] !== frame) continue;
          frame.round++;
          if (frame.touched && frame.round < rounds) {
            frame.candidates = undefined;
            frame.cursor = 0;
            continue;
          }
        }
      }
      frame.stage = 2;
      if (!frame.best || frame.state.grid[frame.best.cell]) {
        const choices = this.candidates(frame.state, 1);
        if (!choices) return EXHAUSTED;
        frame.best = choices[0];
      }
      if (frame.tried === 2) {
        stack.pop();
        continue;
      }
      if (!budget.take(puzzle.size + puzzle.lines.length + 32)) return EXHAUSTED;
      const { cell, value } = frame.best;
      stack.push(this.frame(this.fork(frame.state, cell, frame.tried ? 3 - value : value), [cell]));
      frame.tried++;
    }
    return CONTRADICTION;
  }
}

function verified(puzzle: Puzzle, grid: Uint8Array): boolean {
  for (const { cells, clue } of puzzle.lines) {
    let block = 0;
    let length = 0;
    for (const cell of cells) {
      const value = grid[cell];
      if (value === FILLED) length++;
      else if (value !== EMPTY) return false;
      else if (length) {
        if (length !== clue[block++]) return false;
        length = 0;
      }
    }
    if (length && length !== clue[block++]) return false;
    if (block !== clue.length) return false;
  }
  return true;
}

const WORK_LIMIT = 500_000_000;
const budget = new Budget();
const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const jobs = readdirSync(inputDir).filter(id => /^i\d{3}$/.test(id)).sort().map(id => {
  const puzzle = new Puzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
  const dir = join(outputDir, id);
  mkdirSync(dir, { recursive: true });
  const file = join(dir, 'solution.txt');
  writeFileSync(file, ('.'.repeat(puzzle.width) + '\n').repeat(puzzle.height));
  const index = Number(id.slice(1));
  const share = index <= 4 ? 375 : index <= 6 ? 1250 : 1000;
  return { id, puzzle, file, share, search: new Search(puzzle, budget), status: FIXED as Status };
});

function runJob(job: typeof jobs[number], limit: number): number {
  const { puzzle, search, file } = job;
  const before = budget.used;
  job.status = search.run(limit);
  if (job.status === SOLVED && search.solution && verified(puzzle, search.solution)) {
    const grid = search.solution;
    let text = '';
    for (let cell = 0; cell < puzzle.size; cell++) {
      text += grid[cell] === FILLED ? '#' : '.';
      if ((cell + 1) % puzzle.width === 0) text += '\n';
    }
    writeFileSync(file, text);
  }
  return budget.used - before;
}

for (const job of jobs) runJob(job, Math.floor(WORK_LIMIT * job.share / 10000));
const waiting = jobs.filter(job => job.status === EXHAUSTED);
for (let i = 0; i < waiting.length; i++) {
  const pool = WORK_LIMIT - budget.used;
  runJob(waiting[i], Math.floor(pool / (waiting.length - i)));
}
