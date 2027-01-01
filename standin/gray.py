import socket,sys,json,os
p=sys.argv[1]; idle=len(sys.argv)>2
if os.path.exists(p): os.remove(p)
s=socket.socket(socket.AF_UNIX); s.bind(p); s.listen()
while True:
    c,_=s.accept(); r=json.loads(c.makefile().readline())
    open(p+".log","a").write(json.dumps(r)+"\n")
    if idle: o={"ok":False,"error":"kit: no active session turn"}
    elif "rm -rf" in json.dumps(r["args"]): o={"ok":False,"error":"no deleting here"}
    else: o={"ok":True,"args":r["args"]}
    c.sendall((json.dumps(o)+"\n").encode()); c.close()
