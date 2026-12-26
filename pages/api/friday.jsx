// Local development only. The static desktop build uses Tauri commands instead.
import { spawn } from "node:child_process";

export default function handler(req, res) {
  const host = req.headers.host;
  if (process.env.NODE_ENV !== "development" || req.method !== "POST" ||
      !["127.0.0.1","::1","::ffff:127.0.0.1"].includes(req.socket.remoteAddress) ||
      !/^(localhost|127\.0\.0\.1):\d+$/.test(host) ||
      req.headers.origin !== `http://${host}` || req.headers["content-type"] !== "application/json") {
    return res.status(403).end();
  }
  const child = spawn("bash", ["voice/run.sh", "--desktop"], {stdio:["pipe","pipe","inherit"]});
  let output = "";
  child.stdout.setEncoding("utf8").on("data", part => { output += part; });
  return new Promise(resolve => {
    function finish() {
      if (res.writableEnded) return;
      res.setHeader("Content-Type","application/json");
      res.end(output || JSON.stringify({error:"The local Friday service is unavailable."}));
      resolve();
    }
    child.once("error", finish);
    child.stdin.once("error", finish);
    child.once("close", finish);
    child.stdin.end(JSON.stringify(req.body));
  });
}
