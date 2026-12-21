// Per-cell flag bits for the space map, laid out for fast lookups.
//
// Planning looks tens of millions of cells up per round, and a JS Map with
// millions of entries misses the CPU cache on nearly every one. Here cells are
// bytes in 16x16x16 bricks, so neighbouring cells (the next step of a ray) are
// usually in cache. Only bricks that hold something take memory (4 KB each),
// so the grid needs no fixed bounds and no size limit for small cells.

const BITS = 4;
const SIZE = 1 << BITS;
const MASK = SIZE - 1;
const BRICK_CELLS = SIZE ** 3;

export class CellGrid {
  /** Brick number per brick position, over the box [origin, origin + dims); 0 = nothing there. */
  private directory = new Int32Array(0);
  private x0 = 0;
  private y0 = 0;
  private z0 = 0;
  private nx = 0;
  private ny = 0;
  private nz = 0;
  /** Brick 0 stays all zero, so a lookup in an empty brick needs no special case. */
  private cells = new Uint8Array(BRICK_CELLS * 16);
  private bricks = 1;

  /** The cell's flags, 0 when none were ever set. */
  get(ix: number, iy: number, iz: number): number {
    const bx = (ix >> BITS) - this.x0;
    const by = (iy >> BITS) - this.y0;
    const bz = (iz >> BITS) - this.z0;
    if (bx < 0 || by < 0 || bz < 0 || bx >= this.nx || by >= this.ny || bz >= this.nz) return 0;
    const brick = this.directory[(bx * this.ny + by) * this.nz + bz]!;
    return this.cells[brick * BRICK_CELLS + (((ix & MASK) << (2 * BITS)) | ((iy & MASK) << BITS) | (iz & MASK))]!;
  }

  /** Turns the given flag bits of a cell on or off. */
  set(ix: number, iy: number, iz: number, flags: number, on: boolean): void {
    const brick = this.brickFor(ix >> BITS, iy >> BITS, iz >> BITS);
    const i = brick * BRICK_CELLS + (((ix & MASK) << (2 * BITS)) | ((iy & MASK) << BITS) | (iz & MASK));
    if (on) this.cells[i]! |= flags;
    else this.cells[i]! &= ~flags;
  }

  private brickFor(x: number, y: number, z: number): number {
    if (x < this.x0 || y < this.y0 || z < this.z0 || x >= this.x0 + this.nx || y >= this.y0 + this.ny || z >= this.z0 + this.nz) {
      this.grow(x, y, z);
    }
    const i = ((x - this.x0) * this.ny + (y - this.y0)) * this.nz + (z - this.z0);
    let brick = this.directory[i]!;
    if (!brick) {
      brick = this.directory[i] = this.bricks++;
      if (this.bricks * BRICK_CELLS > this.cells.length) {
        const cells = new Uint8Array(this.cells.length * 2);
        cells.set(this.cells);
        this.cells = cells;
      }
    }
    return brick;
  }

  /** Extends the directory to cover a brick position, with a few to spare on the side that grew. */
  private grow(x: number, y: number, z: number): void {
    const SPARE = 4;
    const extend = (start: number, count: number, v: number): [number, number] => {
      if (!count) return [v - SPARE, 2 * SPARE + 1];
      const lo = v < start ? v - SPARE : start;
      const hi = v >= start + count ? v + SPARE + 1 : start + count;
      return [lo, hi - lo];
    };
    const [x0, nx] = extend(this.x0, this.nx, x);
    const [y0, ny] = extend(this.y0, this.ny, y);
    const [z0, nz] = extend(this.z0, this.nz, z);
    const directory = new Int32Array(nx * ny * nz);
    for (let bx = 0; bx < this.nx; bx++) {
      for (let by = 0; by < this.ny; by++) {
        const from = (bx * this.ny + by) * this.nz;
        const to = ((bx + this.x0 - x0) * ny + (by + this.y0 - y0)) * nz + (this.z0 - z0);
        directory.set(this.directory.subarray(from, from + this.nz), to);
      }
    }
    this.directory = directory;
    [this.x0, this.y0, this.z0, this.nx, this.ny, this.nz] = [x0, y0, z0, nx, ny, nz];
  }
}
