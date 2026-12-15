// Input is an array of arrays of visible messages, each encoded separately.
const { getEncoding } = require("js-tiktoken");
const encoding = getEncoding("o200k_base");
const messages = JSON.parse(require("fs").readFileSync(0, "utf8"));
console.log(JSON.stringify(messages.map(row =>
  row.reduce((n, str) => n + encoding.encode(str).length, 0))));
