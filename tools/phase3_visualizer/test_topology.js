"use strict";
// Test only pure topology builder without browser dependencies.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(require("node:path").join(__dirname,"app.js"),"utf8");
const builder = source.slice(source.indexOf("function buildTopology("),source.indexOf("function showNode("));
const ctx = {percent: x => x == null ? "未记录" : `${(x*100).toFixed(3)}%`,escapeHtml:x=>String(x).replace(/&/g,"&amp;").replace(/</g,"&lt;")};
vm.createContext(ctx);
vm.runInContext(`${builder}\nthis.buildTopology=buildTopology;`,ctx);
const rounds = [
  {depth:1,roots:[{id:"root",parent_id:null,path:[],mass:[1,1],disposition:"root"}],beams:[{id:"10",parent_id:"root",path:[10],token_id:10,mass:[.6,.3],disposition:"width"},{id:"20",parent_id:"root",path:[20],token_id:20,mass:[.4,.7]}]},
  {depth:2,roots:[],beams:[{id:"10/30",parent_id:"10",path:[10,30],token_id:30,mass:[.2,.1]},{id:"99/5",parent_id:"99",path:[99,5],token_id:5,mass:[.1,.2]}]}
];
const first = ctx.buildTopology(rounds,0);
assert.equal(first.nodes.length,3);
assert.equal((first.svg.match(/class="topology-link"/g)||[]).length,2);
assert.ok(!first.svg.includes("99/5"));
assert.equal(first.nodes[0].x,16);
assert.equal(first.nodes[1].x,254);
assert.ok(first.nodes[0].x < first.nodes[1].x);
assert.equal(first.nodes[0].y,first.nodes[1].y); // separate columns, same starting row
assert.equal(first.nodes[1].x,first.nodes[2].x);
assert.notEqual(first.nodes[1].y,first.nodes[2].y);
assert.match(first.svg,/width="492"/); // only root and candidate columns, no blank round columns
const second=ctx.buildTopology(rounds,1);
assert.equal(second.nodes.length,5);
assert.equal((second.svg.match(/class="topology-link"/g)||[]).length,3);
assert.ok(second.nodes[3].x > second.nodes[1].x);
assert.match(second.svg,/父级 99 · 未记录于已选轮次/);
assert.ok(!second.nodes.some(node=>node.beam.id==="99"));
assert.match(second.svg,/Domain 60.000%, Base 30.000%/);
assert.match(second.svg,/role="button"/);
const nextRoot=ctx.buildTopology([{depth:1,roots:[],beams:[{id:"1",parent_id:null,mass:[1,1]}]},{depth:2,roots:[{id:"root",parent_id:null,mass:[1,1]}],beams:[{id:"2",parent_id:"root",mass:[.5,.6]}]}],1);
assert.equal(nextRoot.nodes.length,3);
assert.ok(nextRoot.nodes[0].x < nextRoot.nodes[1].x && nextRoot.nodes[1].x < nextRoot.nodes[2].x);
assert.equal((nextRoot.svg.match(/class="topology-link"/g)||[]).length,1);
const hostile=ctx.buildTopology([{depth:1,roots:[],beams:[{id:"<&",parent_id:"missing<",path:[],token_id:"<script>",mass:[null,.5]}]}],0);
assert.ok(!hostile.svg.includes("<script>"));
assert.match(hostile.svg,/&lt;script>/);
assert.match(hostile.svg,/未记录/);
console.log("topology: separate occupied columns, real links, missing parent, mass, escaping passed");
