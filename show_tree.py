import os

def tree(path, depth=0, max_depth=4, max_files=5):
    if depth > max_depth:
        return
    try:
        items = sorted(os.listdir(path))
    except:
        return
    dirs  = [i for i in items if os.path.isdir(os.path.join(path, i)) and not i.startswith('.')]
    files = [i for i in items if os.path.isfile(os.path.join(path, i))]
    
    for d in dirs:
        print("    " * depth + f"[{d}/]")
        tree(os.path.join(path, d), depth+1, max_depth, max_files)
    
    if files:
        for f in files[:max_files]:
            print("    " * depth + f)
        if len(files) > max_files:
            print("    " * depth + f"... +{len(files)-max_files} more")

tree(".")