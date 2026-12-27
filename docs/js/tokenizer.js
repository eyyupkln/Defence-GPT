// The byte-pair encoding of src/tokenizer.py: digits are never merged, spaces are part of the tokens.
"use strict";

const [LOG, SEP, END] = [2, 3, 4], UNKNOWN_TOKEN = 1, SPECIAL_TOKENS = 5;

// one digit | a word with its leading space | punctuation with its leading space | a space
const PIECE = new RegExp(`\\p{Nd}| ?[\\p{L}\\p{Nl}\\p{No}_]+| ?[^\\p{L}\\p{N}_${SPACE}]+|[${SPACE}]`, "gu");

class Tokenizer {
  constructor({ tokens, merges }) {
    this.tokens = tokens;
    this.idOf = new Map(tokens.map((token, id) => [token, id]));
    this.rank = new Map(merges.map((pair, rank) => [pair.join("\0"), rank]));
  }

  encode(text) {
    return (text.match(PIECE) ?? []).flatMap((piece) => {
      let symbols = [...piece];
      while (symbols.length > 1) { // apply the merge that was learned first
        const ranks = symbols.slice(1).map((right, i) => this.rank.get(`${symbols[i]}\0${right}`) ?? Infinity);
        const best = Math.min(...ranks);
        if (best === Infinity) break;
        const merged = [];
        for (let i = 0; i < symbols.length; i++) merged.push(ranks[i] === best ? symbols[i] + symbols[++i] : symbols[i]);
        symbols = merged;
      }
      return symbols.map((symbol) => this.idOf.get(symbol) ?? UNKNOWN_TOKEN);
    });
  }

  decode(ids) {
    return ids.filter((id) => id >= SPECIAL_TOKENS).map((id) => this.tokens[id]).join("");
  }
}
