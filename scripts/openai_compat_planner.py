"""GPT text planner endpoint for custom and Inner Monologue WidowX agents."""
import json, os, re, threading, time, urllib.error, urllib.request

class Planner:
    def __init__(self):
        self.key = os.environ.get("GETOKEN_API_KEY")
        if not self.key:
            raise RuntimeError("GETOKEN_API_KEY is required")
        self.url = os.environ.get("GETOKEN_API_URL", "").rstrip("/")
        if not self.url:
            raise RuntimeError("GETOKEN_API_URL is required")
        if not self.url.endswith("/chat/completions"):
            self.url += "/chat/completions"
        self.model = os.environ.get("GETOKEN_MODEL", "gpt-6.1-sol")
        self.log_path = os.environ.get("GETOKEN_USAGE_LOG")
        self.lock = threading.Lock()

    @staticmethod
    def parse(text):
        fence=chr(96)*3
        text=text.strip()
        if text.startswith(fence):
            text=re.sub(r"^"+fence+r"(?:json)?\s*","",text,flags=re.I)
            text=re.sub(r"\s*"+fence+r"$","",text)
        start,end=text.find("{"),text.rfind("}")
        if start<0 or end<start:
            raise ValueError("planner output is not JSON")
        return json.loads(text[start:end+1])

    def complete(self,kind,system,user,max_tokens=80):
        body=json.dumps({"model":self.model,"messages":[
          {"role":"system","content":system},{"role":"user","content":user}],
          "temperature":0,"max_tokens":max_tokens}).encode()
        req=urllib.request.Request(self.url,data=body,headers={
          "Authorization":"Bearer "+self.key,"Content-Type":"application/json"})
        started=time.perf_counter()
        try:
            with urllib.request.urlopen(req,timeout=90) as response:
                payload=json.loads(response.read())
            content=payload["choices"][0]["message"]["content"]
            if isinstance(content,list):
                content="".join(part.get("text","") for part in content if isinstance(part,dict))
            if not isinstance(content,str) or not content.strip():
                raise ValueError("empty planner output")
            if self.log_path:
                row={"model":self.model,"planner":kind,
                     "seconds":round(time.perf_counter()-started,4),
                     "usage":payload.get("usage"),"valid_transport":True}
                with self.lock,open(self.log_path,"a",encoding="utf-8") as out:
                    out.write(json.dumps(row)+"\n")
            return content.strip()
        except urllib.error.HTTPError as exc:
            raise RuntimeError("GPT planner HTTP "+str(exc.code)) from None

    def custom(self,context,candidates):
        allowed=list(candidates)
        descriptions={"full":"Continue the complete original task instruction.",
          "grasp":"Retry a grasp when feedback confirms an empty gripper.",
          "place":"Place the target when feedback confirms that it is held."}
        system=("Choose the next WidowX skill from the allowed candidates. Use grasp feedback "
          "and remaining steps; treat grasp state as authoritative. Choose full if uncertain. "
          "Reply only as JSON: {\"skill\":\"full\"}.")
        user="Feedback: "+json.dumps(context,ensure_ascii=False)+"\nAllowed skills: "+json.dumps(
          [{"skill":x,"description":descriptions.get(x,x)} for x in allowed],ensure_ascii=False)
        try:
            choice=self.parse(self.complete("custom",system,user)).get("skill")
        except (ValueError,KeyError,json.JSONDecodeError):
            choice=None
        if choice not in allowed:
            choice="full" if "full" in allowed else allowed[0]
        return {x:float(x==choice) for x in allowed}

    def inner(self,prompt,plans):
        allowed=[list(x) for x in plans]
        system=("You are the planner in the Inner Monologue agent. Follow task, observations, "
          "history, and constraints. Select exactly one complete plan from the allowed plans; "
          "add no actions. Return only JSON such as {\"Plan\":[\"full()\"]}.")
        user=prompt+"\nAllowed complete plans: "+json.dumps(allowed,ensure_ascii=False)
        try:
            choice=self.parse(self.complete("inner_monologue",system,user,96)).get("Plan")
        except (ValueError,KeyError,json.JSONDecodeError):
            choice=None
        if not isinstance(choice,list) or choice not in allowed:
            choice=next((x for x in allowed if x and x[0]=="full()"),allowed[0])
        return json.dumps({"Plan":choice},ensure_ascii=False)

def main():
    import argparse
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,required=True)
    args=parser.parse_args(); planner=Planner()
    class Handler(BaseHTTPRequestHandler):
        def send(self,status,result):
            raw=json.dumps(result,ensure_ascii=False).encode()
            self.send_response(status); self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(raw))); self.end_headers(); self.wfile.write(raw)
        def do_GET(self): self.send(200,{"status":"ok","model":planner.model})
        def do_POST(self):
            try:
                req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "context" in req and "candidates" in req:
                    result={"scores":planner.custom(req["context"],req["candidates"])}
                elif "prompt" in req and "plans" in req:
                    result={"answer":planner.inner(req["prompt"],req["plans"])}
                else: raise ValueError("unknown planner request")
                self.send(200,result)
            except Exception as exc:
                self.send(500,{"error":type(exc).__name__+": "+str(exc)})
        def log_message(self,*args): pass
    ThreadingHTTPServer(("127.0.0.1",args.port),Handler).serve_forever()
if __name__=="__main__": main()
