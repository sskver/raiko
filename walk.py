"""What a drafter and a rule for the number of drafts are worth, from the output of `raiko walk`. Nothing is drawn: from the end
of a text backwards, the time from a token on is that of its round, and for each number of drafts that can be kept its chance
times the time from the token after them on.

python3 walk.py WALK [NAME:TEXTS ..]        texts in a row that belong together, such as agent:12 chat:6
"""
import sys

ENDS = [.1, .2, .3, .4, .5, .6, .7, .8, .9, .97, 2]  # of the steps of SPINE_SURE


def load(path):
    texts = []
    for line in open(path):
        w = line.split()
        if w[0] == 'text':
            texts.append({'start': int(w[1]), 'n': int(w[2]) - int(w[1]), 'round': {}, 'rows': {}})
        elif w[0] == 'round':
            texts[-1]['round'][w[1]] = [float(v) for v in w[2:]]
        else:
            v = [float(v) for v in w[2:]]
            texts[-1]['rows'].setdefault(w[0], []).append(list(zip(v[::2], v[1::2])))
    return texts


def write(text, who, rule):
    """ms and rounds that a text takes"""
    cost, rows, n = text['round'][who], text['rows'][who], text['n']
    time, rounds = [0.0] * (n + 9), [0.0] * (n + 9)
    for at in range(n - 1, -1, -1):
        k = rule(rows[at])
        t, r, chance = cost[k], 1.0, 1.0
        for i in range(k):
            kept = rows[at][i][1]
            t += chance * (1 - kept) * time[at + i + 1]
            r += chance * (1 - kept) * rounds[at + i + 1]
            chance *= kept
        time[at], rounds[at] = t + chance * time[at + k + 1], r + chance * rounds[at + k + 1]
    return time[0], rounds[0]


def step(sure):
    return next(i for i, end in enumerate(ENDS) if sure < end)


def table(texts, who):
    """how often a draft at each depth is kept if those before it are, for how sure the drafter is"""
    seen = [[[(low + min(1, high)), 2.0] for low, high in zip([0] + ENDS, ENDS)] for _ in range(7)]
    for text in texts:
        for row in text['rows'][who]:
            chance = 1.0
            for depth, (sure, kept) in enumerate(row):
                cell = seen[depth][step(sure)]
                cell[0] += chance * kept
                cell[1] += chance
                chance *= kept
    return [[a / b for a, b in depth] for depth in seen]


def until(least, kept=None):
    """drafts as long as all together are kept so often, by the drafter's own odds or by a table"""
    def rule(row):
        chance = 1.0
        for i, (sure, _) in enumerate(row):
            chance *= kept[i][step(sure)] if kept else sure
            if chance < least:
                return i
        return len(row)
    return rule


def main():
    texts, groups, at = load(sys.argv[1]), [], 0
    for name, n in (g.split(':') for g in sys.argv[2:] or [f'all:{10 ** 6}']):
        groups.append((name, texts[at:at + int(n)]))
        at += int(n)
    print('tok/s (tokens a round)'.ljust(30) + ''.join(f'{name:>15}' for name, _ in groups))
    for who in texts[0]['round']:
        # a table must not know the prompt that it is judged with
        tables = {s: table([t for t in texts if t['start'] != s] or texts, who) for s in {t['start'] for t in texts}}
        for own in (True, False):
            for least in (0, .1, .2, .25, .3, .35, .4, .5):
                line = f'{who}, {"own odds" if own else "table"}, {least}'.ljust(30)
                for _, group in groups:
                    sums = [write(t, who, until(least, None if own else tables[t['start']])) for t in group]
                    n = sum(t['n'] for t in group)
                    line += f'{n / sum(s[0] for s in sums) * 1e3:8.1f} ({n / sum(s[1] for s in sums):.2f})'
                print(line)
        print(f'{who}, table from all texts:')
        for depth in table(texts, who):
            print('  [' + ', '.join(f'{v:.2f}' for v in depth) + '],')


main()
