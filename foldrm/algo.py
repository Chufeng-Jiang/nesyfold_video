import math


def split_data_by_item(data, item):
    """
    根据一个条件 item，把数据集 data 分成两组：
    data = [
        ['AAT',  0.49, 0.29, ..., 'cp'],   # 标签是 cp → data_pos
        ['ACEA', 0.07, 0.40, ..., 'im'],   # 标签是 im → data_neg
        ['ACKA', 0.23, 0.67, ..., 'cp'],   # 标签是 cp → data_pos
    ]

    # 结果：
    data_pos = [['AAT', 0.49, ...,'cp'], ['ACKA', 0.23, ..., 'cp']]
    data_neg = [['ACEA', 0.07, ..., 'im']]
    """
    data_pos, data_neg = [], []
    for x in data:
        if evaluate(item, x):
            data_pos.append(x)
        else:
            data_neg.append(x)
    return data_pos, data_neg


def evaluate(item, x):
    """
    判断样本 x 是否被规则 item 覆盖，返回 1（是）或 0（否）。
    这个函数是整个项目的最底层判断单元，
    所有规则匹配、规则学习、预测、解释功能，
    最终都要靠它来判断"一个样本满不满足某个条件或规则"。
    """
    def __eval(i, r, v):
        if isinstance(v, str):
            if r == '==':
                return x[i] == v
            elif r == '!=':
                return x[i] != v
            else:
                return False
        elif isinstance(x[i], str):
            return False
        elif r == '<=':
            return x[i] <= v
        elif r == '>':
            return x[i] > v
        else:
            return False

    def _eval(i):
        if len(i) == 3:
            return __eval(i[0], i[1], i[2])
        elif len(i) == 4:
            return evaluate(i, x)

    if len(item) == 0:
        return 0
    if len(item) == 3:
        return __eval(item[0], item[1], item[2])
    if item[3] == 0 and len(item[1]) > 0 and not all([_eval(i) for i in item[1]]):
        return 0
    if len(item[2]) > 0 and any([_eval(i) for i in item[2]]):
        return 0
    return 1


def cover(item, x):
    return evaluate(item, x)


def classify(items, x):
    """
    给定规则列表 items 和样本 x，返回预测的类别标签。
    """
    for i in items:
        if evaluate(i, x):
            return i[0][2]
    return None


def predict(rules, data):
    """
    对整个数据集 data 中的每个样本逐一调用 classify()，返回所有预测结果的列表。
    """
    ret = []
    for x in data:
        ret.append(classify(rules, x))
    return ret


def gain(tp, fn, tn, fp):
    """
    衡量一个条件把目标类和其他类分开的能力，值越大（越接近0）说明这个条件越有区分力，
    是 best_ig 选最优切分点的评分标准。
    """
    if tp + tn < fp + fn:
        return float('-inf')
    ret = 0
    tot_p, tot_n = float(tp + fp), float(tn + fn)
    tot = float(tot_p + tot_n)
    ret += tp / tot * math.log(tp / tot_p) if tp > 0 else 0
    ret += fp / tot * math.log(fp / tot_p) if fp > 0 else 0
    ret += tn / tot * math.log(tn / tot_n) if tn > 0 else 0
    ret += fn / tot * math.log(fn / tot_n) if fn > 0 else 0
    return ret


def best_ig(data_pos, data_neg, i, used_items=[]):
    """
    best_ig 对单个特征穷举所有可能的切分条件，用前缀和加速计算，
    找出信息增益最大的那个条件，是特征选择的核心计算单元。
    """
    xp, xn, cp, cn = 0, 0, 0, 0
    pos, neg = dict(), dict()
    xs, cs = set(), set()
    for d in data_pos:
        if d[i] not in pos:
            pos[d[i]], neg[d[i]] = 0, 0
        pos[d[i]] += 1.0
        if isinstance(d[i], str):
            cs.add(d[i])
            cp += 1.0
        else:
            xs.add(d[i])
            xp += 1.0
    for d in data_neg:
        if d[i] not in neg:
            pos[d[i]], neg[d[i]] = 0, 0
        neg[d[i]] += 1.0
        if isinstance(d[i], str):
            cs.add(d[i])
            cn += 1.0
        else:
            xs.add(d[i])
            xn += 1.0
    xs, cs = list(xs), list(cs)
    xs.sort()
    cs.sort()
    for j in range(1, len(xs)):
        pos[xs[j]] += pos[xs[j - 1]]
        neg[xs[j]] += neg[xs[j - 1]]
    best, v, r = float('-inf'), float('-inf'), ''
    for x in xs:
        if (i, '<=', x) in used_items or (i, '>', x) in used_items:
            continue
        ig = gain(pos[x], xp - pos[x] + cp, xn - neg[x] + cn, neg[x])
        if best < ig:
            best, v, r = ig, x, '<='
        ig = gain(xp - pos[x], pos[x] + cp, neg[x] + cn, xn - neg[x])
        if best < ig:
            best, v, r = ig, x, '>'
    for c in cs:
        if (i, '==', c) in used_items or (i, '!=', c) in used_items:
            continue
        ig = gain(pos[c], cp - pos[c] + xp, cn - neg[c] + xn, neg[c])
        if best < ig:
            best, v, r = ig, c, '=='
        ig = gain(cp - pos[c] + xp, pos[c], neg[c], cn - neg[c] + xn)
        if best < ig:
            best, v, r = ig, c, '!='
    return best, r, v


def best_item(X_pos, X_neg, used_items=[]):
    """
    best_item 是特征选择的入口，对所有特征调用 best_ig 后取最优结果，
    告诉 learn_rule 下一步应该用哪个条件来细化规则。
    """
    ret = -1, '', ''
    if len(X_pos) == 0 and len(X_neg) == 0:
        return ret
    n = len(X_pos[0]) if len(X_pos) > 0 else len(X_neg[0])
    best = float('-inf')
    for i in range(n - 1):
        ig, r, v = best_ig(X_pos, X_neg, i, used_items)
        if best < ig:
            best = ig
            ret = i, r, v
    return ret


def most(data, i=-1):
    """
    找出数据集中数量最多的类别，返回一个对应的原子条件。
    """
    tab = dict()
    for d in data:
        if d[i] not in tab:
            tab[d[i]] = 0
        tab[d[i]] += 1
    y, n = '', 0
    for t in tab:
        if n <= tab[t]:
            y, n = t, tab[t]
    return i, '==', y


def foldrm(data, ratio=0.5):
    """
    FOLD-RM 的主算法入口，用序贯覆盖策略逐条学习规则，直到所有数据被处理完。
    """
    ret = []
    while len(data) > 0:
        item = most(data) # 找数量最多的类，例如 'cp'
        data_pos, data_neg = split_data_by_item(data, item) # cp 样本 vs 其他所有类
        rule = learn_rule(data_pos, data_neg, [], ratio)  # 用这个划分来学规则
        data_fn = [data_pos[i] for i in range(len(data_pos)) if not cover(rule, data_pos[i])]
        if len(data_fn) == len(data_pos):
            break
        data = data_fn + [data_neg[i] for i in range(len(data_neg)) if not cover(rule, data_neg[i])]
        rule = item, rule[1], rule[2], rule[3]
        ret.append(rule)
    return ret


def learn_rule(data_pos, data_neg, used_items=[], ratio=0.5):
    """
    学习一条完整的规则，包括主体条件（body）和异常规则（exceptions）
    """
    items = []
    while True:
        t = best_item(data_pos, data_neg, used_items + items)
        items.append(t)
        rule = -1, items, [], 0
        data_pos = [data_pos[i] for i in range(len(data_pos)) if cover(rule, data_pos[i])]
        data_neg = [data_neg[i] for i in range(len(data_neg)) if cover(rule, data_neg[i])]
        if t[0] == -1 or len(data_neg) <= len(data_pos) * ratio:
            if t[0] == -1:
                rule = -1, items[:-1], [], 0
            if len(data_neg) > 0 and t[0] != -1:
                ab = fold(data_neg, data_pos, used_items + items, ratio)
                if len(ab) > 0:
                    rule = rule[0], rule[1], ab, 0
            break
    return rule


def fold(data_pos, data_neg, used_items=[], ratio=0.5):
    """
    为主规则学习一组异常规则，逐条覆盖需要被排除的样本 data_neg，直到剩余的 data_neg 足够少。
    """
    ret = []
    while len(data_pos) > 0:
        rule = learn_rule(data_pos, data_neg, used_items, ratio)
        
        # 找出还没被当前异常规则覆盖的样本
        data_fn = [data_pos[i] for i in range(len(data_pos)) if not cover(rule, data_pos[i])]
        if len(data_pos) == len(data_fn):
            break
        data_pos = data_fn
        ret.append(rule)
    return ret


def flatten_rules(rules):
    """
    通过递归遍历嵌套规则树，把所有子规则提取出来独立编号，
    用哈希去重避免重复，最终输出一个可以逐行转换成 ASP 格式的扁平规则列表。
    """
    abrules = []
    ret = []
    rule_map = dict()
    flatten_rules.ab = -2

    def _eval(i):
        if isinstance(i, tuple) and len(i) == 3:
            return i
        elif isinstance(i, tuple):
            return _func(i)

    def _func(rule, root=False):
        t = (tuple(rule[1]), tuple([_eval(i) for i in rule[2]]))
        if t not in rule_map:
            rule_map[t] = rule[0] if root else flatten_rules.ab
            _ret = rule_map[t]
            if root:
                ret.append((_ret, t[0], t[1]))
            else:
                abrules.append((_ret, t[0], t[1]))
                flatten_rules.ab -= 1
        elif root:
            ret.append((rule[0], t[0], t[1]))
        return rule_map[t]

    for r in rules:
        _func(r, root=True)
    return ret + abrules


def add_constraint(rules):
    ret, abrules, rx = [], [], []
    k = 1
    for r in rules:
        if isinstance(r[0], tuple):
            prule = (k, r[1], r[2])
            crule = (r[0], (k,), tuple([i for i in range(1, k)]))
            ret.append(prule)
            rx.append(crule)
            k += 1
        else:
            abrules.append(r)
    return rx + ret + abrules


def justify(rs, x, idx=-1, pos=[]):
    """
    给定样本 x 和规则集 rs，找出哪条规则触发了预测，
    并把整个推理链（包括用到的异常规则）收集到 pos 中，用于生成解释。
    """
    for j in range(len(rs)):
        r = rs[j]
        i, d, ab = r[0], r[1], r[2]
        if idx == -1:
            pos.clear()
            if not isinstance(i, tuple):
                continue
            if not isinstance(d[0], tuple):
                if not all([justify(rs, x, idx=_j, pos=pos)[0] for _j in d]):
                    continue
            else:
                if not all([evaluate(_j, x) for _j in d]):
                    continue
        else:
            if i != idx:
                continue
            if not all([evaluate(_j, x) for _j in d]):
                continue
        if len(ab) > 0 and any([justify(rs, x, idx=_j, pos=pos)[0] for _j in ab]):
            continue
        if r not in pos:
            pos.append(r)
        if idx == -1:
            return i[2], j
        else:
            return 1, j
    if idx != -1:
        for r in rs:
            if r[0] == idx and r not in pos:
                pos.append(r)
    if idx == -1:
        return None, -1
    else:
        return 0, -1
