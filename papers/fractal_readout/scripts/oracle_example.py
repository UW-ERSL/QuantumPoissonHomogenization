from oracle import geometry_oracle, run_basis, chi, W

N, L, c, s = 16, 2, 2, 0x9C6A6A02
n = N.bit_length() - 1
qc = geometry_oracle(N, L, c)
print(f"{qc.num_qubits} qubits, {qc.count_ops()['ccx']} Toffoli gates")

inclusions = mismatches = 0
for i in range(N):
    for j in range(N):
        bits = ([(i >> b) & 1 for b in range(n)] + [(j >> b) & 1 for b in range(n)]
                + [(s >> b) & 1 for b in range(W)] + [0] * (L - c + 1) + [0])
        out = run_basis(qc, bits)
        inclusions += out[-1]
        mismatches += out[-1] != chi(i, j, s, N, L, c) or out[:-1] != bits[:-1]
print(f"{inclusions} inclusion elements of {N*N}, {mismatches} mismatches")
