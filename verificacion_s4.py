import itertools
import numpy as np

TOL = 1e-12

# ----------------------------------------------------------------------------
# Grupo S4
# ----------------------------------------------------------------------------
def compose(s, t):
    """(s t)(i) = s(t(i))."""
    return tuple(s[t[i]] for i in range(4))

def inverse(s):
    inv = [0] * 4
    for i, si in enumerate(s):
        inv[si] = i
    return tuple(inv)

def sign(s):
    """Signo = (-1)^(número de inversiones)."""
    inv = sum(1 for i in range(4) for j in range(i + 1, 4) if s[i] > s[j])
    return -1 if inv % 2 else 1

def cycle_type(s):
    seen, lengths = set(), []
    for i in range(4):
        if i in seen:
            continue
        j, n = i, 0
        while j not in seen:
            seen.add(j)
            j = s[j]
            n += 1
        lengths.append(n)
    return tuple(sorted(lengths, reverse=True))

def cycle_str(s):
    """Notación de ciclos con etiquetas 1..4."""
    seen, out = set(), ""
    for i in range(4):
        if i in seen:
            continue
        cyc, j = [], i
        while j not in seen:
            seen.add(j)
            cyc.append(j + 1)
            j = s[j]
        if len(cyc) > 1:
            out += "(" + "".join(map(str, cyc)) + ")"
    return out or "e"

G = list(itertools.permutations(range(4)))
e = (0, 1, 2, 3)
s1, s2, s3 = (1, 0, 2, 3), (0, 2, 1, 3), (0, 1, 3, 2)   # (12), (23), (34)
GENS = [s1, s2, s3]

# Clases (orden fijo como en el informe)
CLASS_ORDER = [(1, 1, 1, 1), (2, 1, 1), (2, 2), (3, 1), (4,)]
CLASS_NAME = {(1, 1, 1, 1): "C1 e", (2, 1, 1): "C2 (12)", (2, 2): "C3 (12)(34)",
              (3, 1): "C4 (123)", (4,): "C5 (1234)"}
classes = {ct: [g for g in G if cycle_type(g) == ct] for ct in CLASS_ORDER}
N = [len(classes[ct]) for ct in CLASS_ORDER]
order = len(G)

# ----------------------------------------------------------------------------
# Representación natural y representaciones irreducibles (en los generadores)
# ----------------------------------------------------------------------------
def D_nat(s):
    M = np.zeros((4, 4))
    for j in range(4):
        M[s[j], j] = 1.0
    return M

# T2 (estándar): natural restringida a x1+x2+x3+x4 = 0, base ortonormal f_i
F = 0.5 * np.array([[1, -1, -1, 1],
                    [1, -1, 1, -1],
                    [1, 1, -1, -1]], dtype=float).T          # columnas = f_1,f_2,f_3
def D_T2(s):
    return F.T @ D_nat(s) @ F

def D_T1(s):                       # T1 = T2 (x) signo
    return sign(s) * D_T2(s)

def D_A1(s):
    return np.array([[1.0]])

def D_A2(s):
    return np.array([[float(sign(s))]])

# E: acción sobre los 3 emparejamientos {12|34}, {13|24}, {14|23} (S4 -> S3)
PAIRINGS = [frozenset({frozenset({0, 1}), frozenset({2, 3})}),
            frozenset({frozenset({0, 2}), frozenset({1, 3})}),
            frozenset({frozenset({0, 3}), frozenset({1, 2})})]
U = np.array([[1, -1, 0],
              [1, 1, -2]], dtype=float).T                    # columnas = u_1, u_2
U[:, 0] /= np.sqrt(2)
U[:, 1] /= np.sqrt(6)
def Q(s):
    M = np.zeros((3, 3))
    for k, P in enumerate(PAIRINGS):
        img = frozenset(frozenset(s[i] for i in pair) for pair in P)
        M[PAIRINGS.index(img), k] = 1.0
    return M
def D_E(s):
    return U.T @ Q(s) @ U

GEN_IMAGE = {"A1": D_A1, "A2": D_A2, "E": D_E, "T1": D_T1, "T2": D_T2}
NAMES = ["A1", "A2", "E", "T1", "T2"]
DIMS = {"A1": 1, "A2": 1, "E": 2, "T1": 3, "T2": 3}

def extend(fgen):
    """Extiende la representación a todo S4 usando solo las matrices de los
    generadores (BFS sobre palabras).  Si la asignación no fuera un
    homomorfismo, la comprobación de la sección 0 lo detectaría."""
    rep = {e: np.eye(fgen(e).shape[0])}
    frontier = [e]
    gen_mats = {g: fgen(g) for g in GENS}
    while frontier:
        new = []
        for g in frontier:
            for s in GENS:
                h = compose(g, s)
                if h not in rep:
                    rep[h] = rep[g] @ gen_mats[s]
                    new.append(h)
        frontier = new
    return rep

REP = {name: extend(f) for name, f in GEN_IMAGE.items()}

# ----------------------------------------------------------------------------
# Utilidades de impresión
# ----------------------------------------------------------------------------
n_fail = 0
def check(cond, msg):
    global n_fail
    print(("  [OK]   " if cond else "  [FALLA] ") + msg)
    if not cond:
        n_fail += 1

def header(txt):
    print("\n" + "=" * 72 + "\n" + txt + "\n" + "=" * 72)

# ----------------------------------------------------------------------------
# 0. Homomorfismo y unitariedad
# ----------------------------------------------------------------------------
header("0. Homomorfismo D(st) = D(s)D(t) y ortogonalidad de las matrices")
for name in NAMES:
    R = REP[name]
    ok_hom = all(np.allclose(R[compose(s, t)], R[s] @ R[t], atol=TOL)
                 for s in G for t in G)
    ok_orth = all(np.allclose(R[s] @ R[s].T, np.eye(DIMS[name]), atol=TOL) for s in G)
    check(ok_hom, f"{name}: homomorfismo en los 24x24 = 576 pares")
    check(ok_orth, f"{name}: D(s) D(s)^T = 1 para los 24 elementos")

# ----------------------------------------------------------------------------
# 1. Clases de conjugación
# ----------------------------------------------------------------------------
header("1. Clases de conjugación")
def conj_class(g):
    return frozenset(compose(compose(h, g), inverse(h)) for h in G)
distinct = {conj_class(g) for g in G}
check(len(distinct) == 5, f"número de clases de conjugación = {len(distinct)}")
check(all(conj_class(g) == frozenset(classes[cycle_type(g)]) for g in G),
      "conjugación <=> misma estructura de ciclos")
for ct, n in zip(CLASS_ORDER, N):
    cyc = ", ".join(cycle_str(g) for g in classes[ct])
    sg = sign(classes[ct][0])
    print(f"   {CLASS_NAME[ct]:12s} N = {n}   signo = {sg:+d}   elementos: {cyc}")
check(sum(N) == order, f"1 + 6 + 3 + 8 + 6 = {sum(N)} = |S4|")
check(sum(DIMS[n] ** 2 for n in NAMES) == order, "suma de d_i^2 = 24")

# ----------------------------------------------------------------------------
# 2. Tabla de caracteres
# ----------------------------------------------------------------------------
header("2. Tabla de caracteres (trazas de las matrices construidas)")
CHI = np.zeros((5, 5))
for i, name in enumerate(NAMES):
    for k, ct in enumerate(CLASS_ORDER):
        vals = {round(float(np.trace(REP[name][g])), 9) for g in classes[ct]}
        check(len(vals) == 1, f"{name}: el carácter es constante en {CLASS_NAME[ct]}")
        CHI[i, k] = vals.pop()

EXPECTED = np.array([[1, 1, 1, 1, 1],
                     [1, -1, 1, 1, -1],
                     [2, 0, 2, -1, 0],
                     [3, -1, -1, 0, 1],
                     [3, 1, -1, 0, -1]], dtype=float)
check(np.allclose(CHI, EXPECTED), "tabla calculada = tabla del informe")
print("\n          " + "  ".join(f"{CLASS_NAME[c]:>12s}" for c in CLASS_ORDER))
print("   N_k    " + "  ".join(f"{n:12d}" for n in N))
for i, name in enumerate(NAMES):
    print(f"   {name:3s}    " + "  ".join(f"{int(CHI[i, k]):12d}" for k in range(5)))

# ----------------------------------------------------------------------------
# 3. Ortogonalidad de filas
# ----------------------------------------------------------------------------
header("3. Ortogonalidad de filas: (1/|G|) sum_k N_k chi_i chi_j = delta_ij")
Nv = np.array(N, dtype=float)
gram_rows = (CHI * Nv) @ CHI.T / order
print("   matriz de productos internos (filas):")
for i in range(5):
    print("   " + "  ".join(f"{gram_rows[i, j]:6.3f}" for j in range(5)))
check(np.allclose(gram_rows, np.eye(5)), "las 5 filas son ortonormales (15 relaciones)")

# ----------------------------------------------------------------------------
# 4. Ortogonalidad de columnas
# ----------------------------------------------------------------------------
header("4. Ortogonalidad de columnas: sum_i chi_i(Ck) chi_i(Cl) = (|G|/N_k) delta_kl")
gram_cols = CHI.T @ CHI
print("   matriz  sum_i chi_i(Ck) chi_i(Cl):")
for k in range(5):
    print("   " + "  ".join(f"{gram_cols[k, l]:6.2f}" for l in range(5)))
check(np.allclose(gram_cols, np.diag(order / Nv)), "columnas ortogonales, norma 24/N_k (15 relaciones)")

X = np.sqrt(Nv / order) * CHI
check(np.allclose(X @ X.T, np.eye(5)) and np.allclose(X.T @ X, np.eye(5)),
      "X_ik = sqrt(N_k/|G|) chi_i(C_k) es ortogonal: X X^T = X^T X = 1")

# ----------------------------------------------------------------------------
# 5. Gran teorema de ortogonalidad (elementos de matriz)
# ----------------------------------------------------------------------------
header("5. Gran teorema: sum_g D^i_{mu nu}(g)* D^j_{lam kap}(g) = (|G|/d_i) d_ij d_mulam d_nukap")
total, bad = 0, 0
for a, ni in enumerate(NAMES):
    for b, nj in enumerate(NAMES):
        di, dj = DIMS[ni], DIMS[nj]
        for mu, nu, lam, kap in itertools.product(range(di), range(di), range(dj), range(dj)):
            s = sum(np.conj(REP[ni][g][mu, nu]) * REP[nj][g][lam, kap] for g in G)
            target = (order / di) if (a == b and mu == lam and nu == kap) else 0.0
            total += 1
            if abs(s - target) > 1e-10:
                bad += 1
check(bad == 0, f"{total} relaciones de elementos de matriz comprobadas, {bad} fallos")
# ejemplo explícito
s_ex = sum(REP["T2"][g][0, 0] ** 2 for g in G)
print(f"   ejemplo: sum_g [D^T2_11(g)]^2 = {s_ex:.6f}   (esperado 24/3 = 8)")
s_ex = sum(REP["E"][g][0, 1] ** 2 for g in G)
print(f"   ejemplo: sum_g [D^E_12(g)]^2  = {s_ex:.6f}   (esperado 24/2 = 12)")

# ----------------------------------------------------------------------------
# 6. Descomposiciones
# ----------------------------------------------------------------------------
header("6. Descomposición de representaciones reducibles")
chi_nat = np.array([np.trace(D_nat(classes[ct][0])) for ct in CLASS_ORDER])
mult_nat = (CHI * Nv) @ chi_nat / order
norm_nat = (chi_nat * Nv) @ chi_nat / order
print("   chi_nat =", chi_nat.astype(int), "  (chi_nat, chi_nat) =", norm_nat)
print("   multiplicidades de la natural:", {n: round(float(m), 6) for n, m in zip(NAMES, mult_nat)})
check(np.allclose(mult_nat, [1, 0, 0, 0, 1]), "natural = A1 + T2   (T2 = estándar)")

chi_reg = np.array([order if ct == (1, 1, 1, 1) else 0 for ct in CLASS_ORDER], dtype=float)
mult_reg = (CHI * Nv) @ chi_reg / order
check(np.allclose(mult_reg, [DIMS[n] for n in NAMES]),
      "regular = 1 A1 + 1 A2 + 2 E + 3 T1 + 3 T2  (multiplicidad = dimensión)")
chiE = -0.5 * (CHI[0] + CHI[1] + 3 * CHI[3] + 3 * CHI[4])
check(np.allclose(chiE[1:], CHI[2][1:]),
      "chi_E = -(chi_A1 + chi_A2 + 3 chi_T1 + 3 chi_T2)/2 en clases no triviales")
check(np.allclose(CHI[4], CHI[3] * CHI[1]) or np.allclose(CHI[3], CHI[4] * CHI[1]),
      "T1 y T2 se relacionan por el producto con el signo (A2)")

# ----------------------------------------------------------------------------
# 7. Matrices de los generadores (para copiar al informe)
# ----------------------------------------------------------------------------
header("7. Matrices de los generadores en cada irrep")
np.set_printoptions(precision=5, suppress=True)
for name in NAMES:
    for lab, s in zip(["s1=(12)", "s2=(23)", "s3=(34)"], GENS):
        print(f"\n{name}  {lab}\n{REP[name][s]}")

header("RESUMEN")
print("   Todas las verificaciones superadas." if n_fail == 0
      else f"   ATENCIÓN: {n_fail} verificaciones fallaron.")