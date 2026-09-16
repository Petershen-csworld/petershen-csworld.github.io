// Run from any directory: node bin/build-rail-history.cjs
const fs = require("node:fs");
const path = require("node:path");
const root = path.resolve(__dirname, "..");
const data = JSON.parse(fs.readFileSync(path.join(root, "_data/rail_history.json"), "utf8"));
const template = fs.readFileSync(path.join(root, "_includes/rail-history-map.html"), "utf8");
const html = template.replace("@@DATA@@", JSON.stringify(data).replace(/</g, "\\u003c"));
fs.writeFileSync(path.join(root, "assets/html/east-rail-map.html"), html);
console.log(`Built railway atlas: ${data.events.length} snapshots, ${data.stations.length} station sites.`);
