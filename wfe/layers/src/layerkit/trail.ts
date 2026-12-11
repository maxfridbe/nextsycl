/** A trail of levels with a cursor, for "decompose this layer again": each level is the input of one decomposition (its
 *  result belongs to it); pushing makes a child of the level shown and drops the levels that were ahead of it (the
 *  ones the user went back from), going back is `goTo`. Pure. */

export class Trail<T> {
  private items: T[];
  private at: number;

  constructor(first?: T) {
    this.items = first === undefined ? [] : [first];
    this.at = first === undefined ? -1 : 0;
  }

  get length(): number {
    return this.items.length;
  }

  /** index of the level shown (-1 when empty) */
  get index(): number {
    return this.at;
  }

  get current(): T | undefined {
    return this.items[this.at];
  }

  /** every level, root first (the breadcrumb) */
  get all(): readonly T[] {
    return this.items;
  }

  /** a child of the level shown becomes the level shown */
  push(item: T): void {
    this.items = [...this.items.slice(0, this.at + 1), item];
    this.at = this.items.length - 1;
  }

  /** shows level i (forward or back); false when there is none */
  goTo(i: number): boolean {
    if (!Number.isInteger(i) || i < 0 || i >= this.items.length) return false;
    this.at = i;
    return true;
  }

  /** the parent becomes the level shown; the child stays ahead until something is pushed */
  back(): boolean {
    return this.goTo(this.at - 1);
  }

  /** replaces the root (a new picture): the trail starts over */
  reset(first: T): void {
    this.items = [first];
    this.at = 0;
  }

  /** replaces the level shown (its result arrived) */
  replace(item: T): void {
    if (this.at >= 0) this.items[this.at] = item;
  }
}
