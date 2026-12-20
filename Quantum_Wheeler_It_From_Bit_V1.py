# Quantum_Wheeler_It_From_Bit



# =====================================================================
# Quantum_Wheeler_It_From_Bit_V1.py
# =====================================================================
#
# John Archibald Wheeler
# IT FROM BIT
#
# Adaptive Binary Questions
# Conditional Information Gain
# Quantum Answer Interference
# Exact Cardinality Distribution
# Exact Constrained Global MAP
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro
# 16 GB RAM
#
# Lokalna simulacija kvantnog kola.
# Bez izvrsavanja na fizickom kvantnom racunaru.
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import csv
import math
import random
import hashlib
import heapq
import itertools
import re

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


# =====================================================================
# REPRODUKTIVNOST
# =====================================================================

random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_ROWS = 150

DETAILS = False
RUN_INTERNAL_CHECKS = True

EPS = 1.0e-14

HISTORY_WINDOWS = (1, 2, 4, 8, 16)

N_CONTEXTS = 4
N_QUANTUM_CONTEXTS = 8

N_QUBITS = 5

LINE = "=" * 66


# =====================================================================
# PARAMETRI MODELA
# =====================================================================

@dataclass(frozen=True)
class Configuration:

    context_strength: float
    history_strength: float
    interference_angle: float


CONFIGURATIONS = (

    Configuration(32.0, 64.0, math.pi / 8.0),
    Configuration(32.0, 64.0, math.pi / 4.0),

    Configuration(96.0, 128.0, math.pi / 8.0),
    Configuration(96.0, 128.0, math.pi / 4.0),

    Configuration(256.0, 256.0, math.pi / 8.0),
    Configuration(256.0, 256.0, math.pi / 4.0),

    Configuration(512.0, 512.0, math.pi / 8.0),
    Configuration(512.0, 512.0, math.pi / 4.0),

    Configuration(1024.0, 1024.0, math.pi / 8.0),
    Configuration(1024.0, 1024.0, math.pi / 4.0),

)


# =====================================================================
# POMOCNE FUNKCIJE
# =====================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def safe_probability(value):

    return np.clip(value, EPS, 1.0 - EPS)


def format_combination(combination):

    return " ".join(
        f"{int(number):02d}"
        for number in combination
    )


def maximum_run(combination):

    values = sorted(int(x) for x in combination)

    if not values:
        return 0

    longest = 1
    current = 1

    for previous, current_value in zip(
        values[:-1],
        values[1:]
    ):

        if current_value == previous + 1:
            current += 1
        else:
            current = 1

        longest = max(longest, current)

    return longest


def validate_combination(combination):

    values = tuple(int(x) for x in combination)

    require(
        len(values) == DRAW_SIZE,
        "NEXT nema tacno sedam brojeva."
    )

    require(
        len(set(values)) == DRAW_SIZE,
        "NEXT sadrzi duplikate."
    )

    require(
        all(1 <= x <= N_NUMBERS for x in values),
        "NEXT sadrzi broj izvan intervala 1-39."
    )

    require(
        maximum_run(values) <= MAX_CONSECUTIVE,
        "NEXT ima vise od cetiri uzastopna broja."
    )


# =====================================================================
# UCITAVANJE CSV PODATAKA
# =====================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        for line_number, raw_line in enumerate(handle, 1):

            line = raw_line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            parts = [
                x
                for x in re.split(r"[,;\s|]+", line)
                if x
            ]

            if len(parts) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem sedam brojeva, dobijeno {len(parts)}."
                )

            try:

                values = tuple(int(x) for x in parts)

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(values)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: duplikat."
                )

            if min(values) < 1 or max(values) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(tuple(sorted(values)))

    if len(rows) < MIN_ROWS:

        raise ValueError(
            f"{path.name}: nedovoljno istorijskih kola."
        )

    draws = np.asarray(rows, dtype=np.int16)

    return draws


def encode_draws(draws):

    n = len(draws)

    encoded = np.zeros(
        (n, N_NUMBERS),
        dtype=np.uint8
    )

    row_indices = np.arange(n)[:, None]

    encoded[row_indices, draws - 1] = 1

    require(
        np.all(encoded.sum(axis=1) == DRAW_SIZE),
        "Pogresno binarno kodiranje CSV podataka."
    )

    return encoded


# =====================================================================
# WHEELER
# ISTORIJSKA BINARNA PITANJA
# =====================================================================
#
# Za svaki broj i svaki istorijski prozor postavljamo pitanje:
#
# Da li se broj pojavio u prethodnih L kola?
#
# Red t koristi samo redove sa indeksima manjim od t.
#
# Poslednji red predstavlja nepoznato NEXT kolo.
#
# =====================================================================

def build_historical_questions(encoded):

    n, width = encoded.shape

    cumulative = np.zeros(
        (n + 1, width),
        dtype=np.int32
    )

    cumulative[1:] = np.cumsum(
        encoded,
        axis=0,
        dtype=np.int32
    )

    times = np.arange(n + 1)

    blocks = []
    descriptions = []

    for window in HISTORY_WINDOWS:

        start = np.maximum(0, times - window)

        occurrences = (
            cumulative[times] -
            cumulative[start]
        )

        answers = (occurrences > 0).astype(np.uint8)

        blocks.append(answers)

        for number in range(width):

            descriptions.append(
                (window, number + 1)
            )

    questions = np.concatenate(
        blocks,
        axis=1
    )

    return questions, tuple(descriptions)


# =====================================================================
# INFORMACIONA TEORIJA
# =====================================================================

def binary_entropy(probability):

    p = np.asarray(
        probability,
        dtype=np.float64
    )

    p = np.clip(p, 0.0, 1.0)

    q = 1.0 - p

    result = -(
        p * np.log(np.maximum(p, EPS)) +
        q * np.log(np.maximum(q, EPS))
    )

    return result


def conditional_information_matrix(
    targets,
    history,
    contexts
):

    n = len(targets)

    target_count = targets.shape[1]
    question_count = history.shape[1]

    information = np.zeros(
        (target_count, question_count),
        dtype=np.float64
    )

    for context in range(N_CONTEXTS):

        mask = contexts == context

        count = int(np.count_nonzero(mask))

        if count == 0:
            continue

        y = targets[mask].astype(np.float64)
        h = history[mask].astype(np.float64)

        y_count = y.sum(axis=0)
        h_count = h.sum(axis=0)

        joint = y.T @ h

        positive_count = h_count[None, :]
        negative_count = count - positive_count

        positive_success = joint

        negative_success = (
            y_count[:, None] -
            joint
        )

        p_positive = np.divide(
            positive_success,
            positive_count,
            out=np.zeros_like(joint),
            where=positive_count > 0
        )

        p_negative = np.divide(
            negative_success,
            negative_count,
            out=np.zeros_like(joint),
            where=negative_count > 0
        )

        initial_entropy = binary_entropy(
            y_count / count
        )[:, None]

        remaining_entropy = (

            positive_count / count *
            binary_entropy(p_positive)

            +

            negative_count / count *
            binary_entropy(p_negative)

        )

        information += (
            count / n
        ) * (
            initial_entropy -
            remaining_entropy
        )

    return np.maximum(information, 0.0)


def information_from_context(
    targets,
    contexts
):

    n = len(targets)

    prior = targets.mean(axis=0)

    initial_entropy = binary_entropy(prior)

    remaining = np.zeros(
        targets.shape[1],
        dtype=np.float64
    )

    for context in range(N_CONTEXTS):

        mask = contexts == context

        count = int(mask.sum())

        if count == 0:
            continue

        conditional = targets[mask].mean(axis=0)

        remaining += (
            count / n
        ) * binary_entropy(conditional)

    return np.maximum(
        initial_entropy - remaining,
        0.0
    )


# =====================================================================
# ADAPTIVNI REDOSLED PITANJA
# =====================================================================
#
# Svako novo pitanje bira se prema:
#
# I(Y ; prethodna dva odgovora)
#
# +
#
# max I(Y ; istorijsko pitanje | prethodna dva odgovora)
#
# I je uzajamna informacija.
#
# Nema unapred zadatog redosleda brojeva.
#
# =====================================================================

@dataclass
class QuestionStructure:

    order: np.ndarray
    history_indices: np.ndarray
    information_gain: np.ndarray


def learn_question_structure(
    targets,
    history
):

    n, width = targets.shape

    require(
        n == len(history),
        "Razlicite duzine ciljeva i istorije."
    )

    remaining = list(range(width))

    order = []
    selected_history = []
    gains = []

    contexts = np.zeros(
        n,
        dtype=np.int64
    )

    while remaining:

        candidate_numbers = np.asarray(
            remaining,
            dtype=np.int64
        )

        candidate_targets = targets[
            :,
            candidate_numbers
        ]

        history_information = (
            conditional_information_matrix(
                candidate_targets,
                history,
                contexts
            )
        )

        best_history = np.argmax(
            history_information,
            axis=1
        )

        history_gain = history_information[
            np.arange(len(remaining)),
            best_history
        ]

        context_gain = information_from_context(
            candidate_targets,
            contexts
        )

        total_gain = context_gain + history_gain

        selected_position = int(
            np.argmax(total_gain)
        )

        selected_number = remaining.pop(
            selected_position
        )

        selected_question = int(
            best_history[selected_position]
        )

        order.append(selected_number)

        selected_history.append(
            selected_question
        )

        gains.append(
            float(total_gain[selected_position])
        )

        contexts = (
            ((contexts & 1) << 1) |
            targets[:, selected_number].astype(np.int64)
        )

    order = np.asarray(order, dtype=np.int64)

    require(
        np.array_equal(
            np.sort(order),
            np.arange(width)
        ),
        "Redosled pitanja nije permutacija."
    )

    return QuestionStructure(

        order=order,

        history_indices=np.asarray(
            selected_history,
            dtype=np.int64
        ),

        information_gain=np.asarray(
            gains,
            dtype=np.float64
        )

    )


# =====================================================================
# NAUCENE USLOVNE RASPODELE
# =====================================================================

@dataclass
class AnswerStatistics:

    structure: QuestionStructure

    marginal: np.ndarray

    context_total: np.ndarray
    context_success: np.ndarray

    joint_total: np.ndarray
    joint_success: np.ndarray

    pooled_context: np.ndarray


def learn_answer_statistics(
    targets,
    history,
    structure
):

    n, width = targets.shape

    ordered = targets[
        :,
        structure.order
    ]

    marginal = ordered.mean(
        axis=0,
        dtype=np.float64
    )

    context_total = np.zeros(
        (width, N_CONTEXTS),
        dtype=np.float64
    )

    context_success = np.zeros_like(
        context_total
    )

    joint_total = np.zeros(
        (width, N_QUANTUM_CONTEXTS),
        dtype=np.float64
    )

    joint_success = np.zeros_like(
        joint_total
    )

    contexts = np.zeros(
        n,
        dtype=np.int64
    )

    for position in range(width):

        answer = ordered[
            :,
            position
        ].astype(np.int64)

        selected_history = history[
            :,
            structure.history_indices[position]
        ].astype(np.int64)

        joint_context = (
            2 * contexts +
            selected_history
        )

        context_total[position] = np.bincount(
            contexts,
            minlength=N_CONTEXTS
        )

        context_success[position] = np.bincount(
            contexts,
            weights=answer,
            minlength=N_CONTEXTS
        )

        joint_total[position] = np.bincount(
            joint_context,
            minlength=N_QUANTUM_CONTEXTS
        )

        joint_success[position] = np.bincount(
            joint_context,
            weights=answer,
            minlength=N_QUANTUM_CONTEXTS
        )

        contexts = (
            ((contexts & 1) << 1) |
            answer
        )

    # Zajednicka empirijska raspodela za puna dva prethodna odgovora.

    pooled_total = context_total[2:].sum(axis=0)

    pooled_success = context_success[2:].sum(axis=0)

    global_empirical = float(ordered.mean())

    pooled_context = np.divide(

        pooled_success,
        pooled_total,

        out=np.full(
            N_CONTEXTS,
            global_empirical,
            dtype=np.float64
        ),

        where=pooled_total > 0

    )

    require(
        np.all(context_success <= context_total),
        "Neispravna statistika konteksta."
    )

    require(
        np.all(joint_success <= joint_total),
        "Neispravna zajednicka statistika."
    )

    return AnswerStatistics(

        structure=structure,

        marginal=marginal,

        context_total=context_total,
        context_success=context_success,

        joint_total=joint_total,
        joint_success=joint_success,

        pooled_context=pooled_context

    )


# =====================================================================
# WHEELEROVE DVE PUTANJE ODGOVORA
# =====================================================================
#
# Putanja A:
#     P(odgovor | prethodna dva odgovora)
#
# Putanja B:
#     P(odgovor | prethodna dva odgovora,
#                 izabrano istorijsko pitanje)
#
# Obe putanje su naucene iz trening podataka.
#
# Jacina povlacenja prema zajednickoj empirijskoj raspodeli
# bira se hronoloskom validacijom.
#
# =====================================================================

def construct_answer_paths(
    statistics,
    configuration
):

    width = len(statistics.marginal)

    context_strength = configuration.context_strength
    history_strength = configuration.history_strength

    baseline = np.broadcast_to(
        statistics.pooled_context,
        (width, N_CONTEXTS)
    ).copy()

    # Prva dva pitanja nemaju dva stvarna prethodna odgovora.

    baseline[0, :] = statistics.marginal[0]
    baseline[1, :] = statistics.marginal[1]

    # Empirijska margina svakog broja ucestvuje u regularizaciji.

    baseline = (
        0.5 * baseline +
        0.5 * statistics.marginal[:, None]
    )

    path_a_context = (

        statistics.context_success +

        context_strength * baseline

    ) / (

        statistics.context_total +
        context_strength

    )

    path_a = np.repeat(
        path_a_context,
        2,
        axis=1
    )

    path_b = (

        statistics.joint_success +

        history_strength * path_a

    ) / (

        statistics.joint_total +
        history_strength

    )

    path_a = safe_probability(path_a)
    path_b = safe_probability(path_b)

    return path_a, path_b


# =====================================================================
# QUANTUM WHEELER ANSWER INTERFEROMETER
# =====================================================================
#
# Qubit 0:
#     odgovor NE / DA
#
# Qubiti 1, 2, 3:
#     tri bita konteksta
#
# Qubit 4:
#     superpozicija dve putanje
#
# 2^5 = 32 amplitude.
#
# Osam konteksta:
#
#     00 0
#     00 1
#     01 0
#     01 1
#     10 0
#     10 1
#     11 0
#     11 1
#
# Prva dva bita daju prethodne odgovore.
# Treci bit daje odgovor na istorijsko pitanje.
#
# Uniformna superpozicija ovde sluzi za paralelno adresiranje
# svih konteksta kvantnog kola.
#
# Prediktivne verovatnoce odgovora uce se iz podataka.
#
# =====================================================================

class WheelerInterferometer:

    def __init__(self):

        self.n_qubits = N_QUBITS

        self.answer_qubit = 0

        self.controls = (1, 2, 3, 4)

        self.path_qubit = 4

        self.control_count = len(self.controls)

        self.dimension = 1 << self.control_count

        self.gray_codes = np.asarray(

            [
                i ^ (i >> 1)
                for i in range(self.dimension)
            ],

            dtype=np.int64

        )

        # Walsh-Hadamard koeficijenti za egzaktno razlaganje
        # kontrolisanih RY rotacija u RY i CX kapije.

        self.walsh = np.empty(
            (self.dimension, self.dimension),
            dtype=np.float64
        )

        for row in range(self.dimension):

            gray = int(self.gray_codes[row])

            for column in range(self.dimension):

                parity = (
                    gray & column
                ).bit_count() & 1

                self.walsh[row, column] = (
                    -1.0 if parity else 1.0
                )

        self.walsh /= self.dimension

        self.control_sequence = []

        for index in range(self.dimension):

            current_gray = int(
                self.gray_codes[index]
            )

            next_gray = int(
                self.gray_codes[
                    (index + 1) % self.dimension
                ]
            )

            difference = current_gray ^ next_gray

            require(
                difference > 0 and
                (difference & (difference - 1)) == 0,
                "Neispravan Gray redosled."
            )

            changed_bit = difference.bit_length() - 1

            self.control_sequence.append(
                self.controls[changed_bit]
            )

    def multiplexed_rotation(
        self,
        circuit,
        probabilities
    ):

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64
        )

        require(
            probabilities.shape == (self.dimension,),
            "Pogresan broj kontrolisanih rotacija."
        )

        probabilities = np.clip(
            probabilities,
            0.0,
            1.0
        )

        requested_angles = (
            2.0 *
            np.arcsin(np.sqrt(probabilities))
        )

        elementary_angles = (
            self.walsh @ requested_angles
        )

        for angle, control in zip(
            elementary_angles,
            self.control_sequence
        ):

            circuit.ry(
                float(angle),
                self.answer_qubit
            )

            circuit.cx(
                int(control),
                self.answer_qubit
            )

    def build_circuit(
        self,
        path_a,
        path_b,
        interference_angle
    ):

        path_a = np.asarray(
            path_a,
            dtype=np.float64
        )

        path_b = np.asarray(
            path_b,
            dtype=np.float64
        )

        require(
            path_a.shape == (8,),
            "Putanja A mora imati osam konteksta."
        )

        require(
            path_b.shape == (8,),
            "Putanja B mora imati osam konteksta."
        )

        require(
            np.all(np.isfinite(path_a)) and
            np.all(np.isfinite(path_b)),
            "Putanja sadrzi neispravne vrednosti."
        )

        circuit = QuantumCircuit(
            self.n_qubits
        )

        # Superpozicija svih konteksta.

        circuit.h(1)
        circuit.h(2)
        circuit.h(3)

        # Superpozicija dve naucene putanje.

        circuit.h(self.path_qubit)

        probabilities = np.concatenate(
            (path_a, path_b)
        )

        # Kontrolisano kodiranje odgovora.

        self.multiplexed_rotation(
            circuit,
            probabilities
        )

        # Koherentno spajanje putanja.
        #
        # Izlazna grana |0> sadrzi:
        #
        # cos(angle) * amplitude_A
        # +
        # sin(angle) * amplitude_B

        circuit.ry(
            -2.0 * float(interference_angle),
            self.path_qubit
        )

        return circuit

    def evolve(
        self,
        path_a,
        path_b,
        interference_angle
    ):

        circuit = self.build_circuit(
            path_a,
            path_b,
            interference_angle
        )

        state = Statevector.from_instruction(
            circuit
        )

        amplitudes = np.asarray(
            state.data,
            dtype=np.complex128
        )

        norm = float(
            np.vdot(amplitudes, amplitudes).real
        )

        require(
            abs(norm - 1.0) < 1.0e-10,
            "Qiskit stanje nije normalizovano."
        )

        # Qiskit koristi little-endian indeksiranje.
        #
        # index = answer + 2 * context + 16 * path
        #
        # Grana path=0 zauzima prvih 16 amplituda.

        output = amplitudes[:16].reshape(8, 2)

        born = np.abs(output) ** 2

        branch_mass = born.sum(axis=1)

        require(
            np.all(branch_mass > EPS),
            "Interferenciona grana ima nultu masu."
        )

        conditional = (
            born / branch_mass[:, None]
        )

        require(
            np.allclose(
                conditional.sum(axis=1),
                1.0,
                atol=1.0e-12,
                rtol=0.0
            ),
            "Kvantni odgovori nisu normalizovani."
        )

        return conditional[:, 1].copy()


# =====================================================================
# KVANTNA PREDIKTIVNA RASPODELA
# =====================================================================

@dataclass
class WheelerModel:

    structure: QuestionStructure

    configuration: Configuration

    quantum_probabilities: np.ndarray

    classical_reference: np.ndarray


def build_quantum_model(
    statistics,
    configuration,
    interferometer
):

    path_a, path_b = construct_answer_paths(
        statistics,
        configuration
    )

    width = path_a.shape[0]

    quantum_probabilities = np.empty(
        (width, N_QUANTUM_CONTEXTS),
        dtype=np.float64
    )

    for position in range(width):

        quantum_probabilities[position] = (
            interferometer.evolve(

                path_a[position],

                path_b[position],

                configuration.interference_angle

            )
        )

    quantum_probabilities = safe_probability(
        quantum_probabilities
    )

    require(
        np.all(np.isfinite(quantum_probabilities)),
        "Neispravna kvantna raspodela."
    )

    # Referenca koristi iste naucene putanje bez interferencije.
    # Sluzice za odvojenu proveru efekta kvantnog spajanja.

    angle = configuration.interference_angle

    a = math.cos(angle) ** 2
    b = math.sin(angle) ** 2

    classical_reference = safe_probability(
        a * path_a + b * path_b
    )

    return WheelerModel(

        structure=statistics.structure,

        configuration=configuration,

        quantum_probabilities=quantum_probabilities,

        classical_reference=classical_reference

    )


# =====================================================================
# KONTEKSTUALNA PITANJA ZA KONKRETNO KOLO
# =====================================================================

def select_history_answers(
    model,
    history
):

    return history[
        :,
        model.structure.history_indices
    ].astype(np.int64)


def materialize_probabilities(
    probability_table,
    history_answers
):

    history_answers = np.asarray(
        history_answers,
        dtype=np.int64
    )

    if history_answers.ndim == 1:

        history_answers = history_answers[
            None,
            :
        ]

    batch, width = history_answers.shape

    probabilities = np.empty(
        (batch, width, N_CONTEXTS),
        dtype=np.float64
    )

    positions = np.arange(width)[None, :]

    for context in range(N_CONTEXTS):

        indices = (
            2 * context +
            history_answers
        )

        probabilities[:, :, context] = (
            probability_table[
                positions,
                indices
            ]
        )

    return probabilities


# =====================================================================
# EXACT CARDINALITY DISTRIBUTION
# =====================================================================
#
# Za binarne odgovore b_1 ... b_39:
#
# P(b | istorija) =
#
# proizvod P(b_i | b_(i-2), b_(i-1), istorija_i)
#
# Uslov:
#
# sum(b_i) = 7
#
# Z_7 je ukupna masa svih putanja sa tacno sedam DA.
#
# Z_7 racunamo dinamickim programiranjem.
#
# Nema aproksimacije uzorkovanjem.
#
# =====================================================================

def exact_cardinality_mass(
    probabilities,
    cardinality
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    batch, width, contexts = probabilities.shape

    require(
        contexts == N_CONTEXTS,
        "Neispravan broj konteksta."
    )

    require(
        0 <= cardinality <= width,
        "Neispravan kardinalitet."
    )

    dp = np.zeros(
        (batch, cardinality + 1, N_CONTEXTS),
        dtype=np.float64
    )

    dp[:, 0, 0] = 1.0

    for position in range(width):

        next_dp = np.zeros_like(dp)

        for context in range(N_CONTEXTS):

            p = probabilities[
                :,
                position,
                context
            ][:, None]

            old_mass = dp[
                :,
                :,
                context
            ]

            next_zero = (
                (context & 1) << 1
            )

            next_one = next_zero | 1

            next_dp[
                :,
                :,
                next_zero
            ] += (
                old_mass * (1.0 - p)
            )

            if cardinality > 0:

                next_dp[
                    :,
                    1:,
                    next_one
                ] += (

                    old_mass[:, :-1] *
                    p

                )

        dp = next_dp

    mass = dp[
        :,
        cardinality,
        :
    ].sum(axis=1)

    require(
        np.all(np.isfinite(mass)),
        "Neispravan normalizacioni faktor."
    )

    require(
        np.all(mass >= 0.0) and
        np.all(mass <= 1.0 + 1.0e-10),
        "Normalizacioni faktor izvan granica."
    )

    return mass


# =====================================================================
# VEROVATNOCA POSMATRANE KOMBINACIJE
# =====================================================================

def observed_log_probability(
    probabilities,
    ordered_targets
):

    batch, width, _ = probabilities.shape

    ordered_targets = np.asarray(
        ordered_targets,
        dtype=np.int64
    )

    require(
        ordered_targets.shape == (batch, width),
        "Neispravna dimenzija odgovora."
    )

    rows = np.arange(batch)

    contexts = np.zeros(
        batch,
        dtype=np.int64
    )

    result = np.zeros(
        batch,
        dtype=np.float64
    )

    for position in range(width):

        p = probabilities[
            rows,
            position,
            contexts
        ]

        answers = ordered_targets[
            :,
            position
        ]

        result += np.where(

            answers == 1,

            np.log(p),

            np.log1p(-p)

        )

        contexts = (
            ((contexts & 1) << 1) |
            answers
        )

    return result


# =====================================================================
# NEGATIVE LOG LIKELIHOOD
# =====================================================================

def score_distribution(
    model,
    history,
    targets,
    use_quantum=True
):

    require(
        len(history) == len(targets),
        "Neuskladjen broj uzoraka."
    )

    require(
        np.all(targets.sum(axis=1) == DRAW_SIZE),
        "Ciljna kombinacija nema sedam brojeva."
    )

    history_answers = select_history_answers(
        model,
        history
    )

    if use_quantum:

        table = model.quantum_probabilities

    else:

        table = model.classical_reference

    probabilities = materialize_probabilities(
        table,
        history_answers
    )

    ordered_targets = targets[
        :,
        model.structure.order
    ]

    log_joint = observed_log_probability(
        probabilities,
        ordered_targets
    )

    normalizer = exact_cardinality_mass(
        probabilities,
        DRAW_SIZE
    )

    require(
        np.all(normalizer > 0.0),
        "Nulta masa kombinacija sa sedam brojeva."
    )

    conditional_log = (
        log_joint -
        np.log(normalizer)
    )

    require(
        np.all(conditional_log <= 1.0e-9),
        "Uslovna verovatnoca veca od jedan."
    )

    nll = -float(np.mean(conditional_log))

    require(
        math.isfinite(nll),
        "NLL nije konacan."
    )

    return nll


# =====================================================================
# EGZAKTNI MAKSIMUM BINARNIH ODGOVORA
# =====================================================================
#
# Maksimizacija se vrsi nad celom zajednickom raspodelom.
#
# Stanje:
#
#     indeks pitanja
#     broj dosadasnjih DA
#     dva poslednja odgovora
#
# Dodatno se mogu fiksirati pojedini odgovori.
#
# To omogucava egzaktno resavanje ogranicenja
# najvise cetiri uzastopna broja.
#
# =====================================================================

@dataclass
class MAPSolution:

    log_probability: float
    mask: int


def solve_binary_map(
    probabilities,
    order,
    cardinality,
    forced_yes=0,
    forced_no=0
):

    width = len(order)

    if forced_yes & forced_no:
        return None

    if forced_yes.bit_count() > cardinality:
        return None

    if width - forced_no.bit_count() < cardinality:
        return None

    log_yes = np.log(probabilities)

    log_no = np.log1p(-probabilities)

    # Stanje (broj DA, kontekst)
    # Vrednost (log-verovatnoca, maska izabranih brojeva)

    states = {
        (0, 0): (0.0, 0)
    }

    for position in range(width):

        number_index = int(order[position])

        bit = 1 << number_index

        must_yes = bool(forced_yes & bit)
        must_no = bool(forced_no & bit)

        remaining = width - position - 1

        next_states = {}

        for (count, context), (
            old_score,
            old_mask
        ) in states.items():

            shifted = (
                (context & 1) << 1
            )

            if not must_yes:

                if count + remaining >= cardinality:

                    key = (count, shifted)

                    score = (
                        old_score +
                        float(log_no[position, context])
                    )

                    previous = next_states.get(key)

                    if (
                        previous is None or
                        score > previous[0] or
                        (
                            score == previous[0] and
                            old_mask < previous[1]
                        )
                    ):

                        next_states[key] = (
                            score,
                            old_mask
                        )

            if not must_no and count < cardinality:

                new_count = count + 1

                if new_count + remaining >= cardinality:

                    key = (
                        new_count,
                        shifted | 1
                    )

                    score = (
                        old_score +
                        float(log_yes[position, context])
                    )

                    new_mask = old_mask | bit

                    previous = next_states.get(key)

                    if (
                        previous is None or
                        score > previous[0] or
                        (
                            score == previous[0] and
                            new_mask < previous[1]
                        )
                    ):

                        next_states[key] = (
                            score,
                            new_mask
                        )

        states = next_states

        if not states:
            return None

    candidates = [

        (score, mask)

        for (count, context), (score, mask)
        in states.items()

        if count == cardinality

    ]

    if not candidates:
        return None

    best_score, best_mask = max(

        candidates,

        key=lambda item: (
            item[0],
            -item[1]
        )

    )

    return MAPSolution(
        log_probability=float(best_score),
        mask=int(best_mask)
    )


# =====================================================================
# OGRANICENJE UZASTOPNIH BROJEVA
# =====================================================================

def first_forbidden_run(
    mask,
    width,
    maximum_allowed
):

    required_length = maximum_allowed + 1

    if required_length > width:
        return 0

    template = (
        (1 << required_length) - 1
    )

    for start in range(
        width - required_length + 1
    ):

        run_mask = template << start

        if mask & run_mask == run_mask:

            return run_mask

    return 0


def mask_to_combination(
    mask,
    width
):

    return tuple(

        index + 1

        for index in range(width)

        if mask & (1 << index)

    )


# =====================================================================
# EXACT CONSTRAINED GLOBAL MAP
# =====================================================================
#
# Ako maksimum sadrzi zabranjeni niz od pet brojeva,
# prostor se deli na disjunktne podprobleme.
#
# Svaki podproblem uklanja prvi moguci broj tog niza,
# uz fiksiranje svih prethodnih brojeva niza.
#
# Maksimum svakog podproblema racuna se egzaktno.
#
# Prioritetna pretraga zavrsava kada prvi dozvoljeni
# maksimum postane najveci preostali kandidat.
#
# Nema naknadnog menjanja brojeva.
# Nema heuristickog dopunjavanja.
#
# =====================================================================

def exact_constrained_map(
    probabilities,
    order,
    cardinality,
    maximum_allowed
):

    width = len(order)

    root = solve_binary_map(

        probabilities,

        order,

        cardinality

    )

    require(
        root is not None,
        "Ne postoji inicialni MAP maksimum."
    )

    serial = itertools.count()

    queue = []

    heapq.heappush(

        queue,

        (
            -root.log_probability,
            next(serial),
            0,
            0,
            root
        )

    )

    expanded = 0

    while queue:

        (
            negative_score,
            _,
            forced_yes,
            forced_no,
            solution
        ) = heapq.heappop(queue)

        expanded += 1

        conflict = first_forbidden_run(

            solution.mask,

            width,

            maximum_allowed

        )

        if conflict == 0:

            require(
                solution.mask.bit_count() == cardinality,
                "MAP ima pogresan broj odgovora DA."
            )

            return solution, expanded

        free_conflict = (
            conflict & ~forced_yes
        )

        if free_conflict == 0:

            continue

        prefix_yes = forced_yes

        remaining_bits = free_conflict

        while remaining_bits:

            bit = remaining_bits & -remaining_bits

            remaining_bits ^= bit

            child_yes = prefix_yes

            child_no = forced_no | bit

            child = solve_binary_map(

                probabilities,

                order,

                cardinality,

                forced_yes=child_yes,

                forced_no=child_no

            )

            if child is not None:

                heapq.heappush(

                    queue,

                    (
                        -child.log_probability,
                        next(serial),
                        child_yes,
                        child_no,
                        child
                    )

                )

            prefix_yes |= bit

    raise RuntimeError(
        "Ne postoji dozvoljena kombinacija."
    )


# =====================================================================
# PROVERA LOG-VEROVATNOCE JEDNE MASKE
# =====================================================================

def mask_log_probability(
    probabilities,
    order,
    mask
):

    context = 0

    score = 0.0

    for position, number_index in enumerate(order):

        answer = (
            mask >> int(number_index)
        ) & 1

        p = float(
            probabilities[position, context]
        )

        if answer:

            score += math.log(p)

        else:

            score += math.log1p(-p)

        context = (
            ((context & 1) << 1) |
            answer
        )

    return score


# =====================================================================
# NEXT
# =====================================================================

@dataclass
class NextPrediction:

    combination: tuple

    log_probability: float

    normalizer: float

    probabilities: np.ndarray

    order: np.ndarray

    expanded_nodes: int


def predict_next(
    model,
    next_history
):

    selected = next_history[
        model.structure.history_indices
    ]

    probabilities = materialize_probabilities(

        model.quantum_probabilities,

        selected

    )[0]

    normalizer = float(

        exact_cardinality_mass(

            probabilities[None, :, :],

            DRAW_SIZE

        )[0]

    )

    require(
        normalizer > 0.0,
        "NEXT raspodela nema masu za sedam brojeva."
    )

    solution, expanded = exact_constrained_map(

        probabilities,

        model.structure.order,

        DRAW_SIZE,

        MAX_CONSECUTIVE

    )

    combination = mask_to_combination(

        solution.mask,

        N_NUMBERS

    )

    validate_combination(combination)

    direct_score = mask_log_probability(

        probabilities,

        model.structure.order,

        solution.mask

    )

    require(
        abs(
            direct_score -
            solution.log_probability
        ) < 1.0e-10,
        "MAP i direktna verovatnoca se ne slazu."
    )

    conditional_log = (
        solution.log_probability -
        math.log(normalizer)
    )

    require(
        conditional_log <= 1.0e-9,
        "NEXT ima neispravnu uslovnu verovatnocu."
    )

    return NextPrediction(

        combination=combination,

        log_probability=conditional_log,

        normalizer=normalizer,

        probabilities=probabilities.copy(),

        order=model.structure.order.copy(),

        expanded_nodes=expanded

    )


# =====================================================================
# PRIPREMA TRENINGA
# =====================================================================

def fit_statistics(
    targets,
    history
):

    require(
        len(targets) == len(history),
        "Neuskladjeni podaci za ucenje."
    )

    structure = learn_question_structure(

        targets,

        history

    )

    statistics = learn_answer_statistics(

        targets,

        history,

        structure

    )

    return statistics


# =====================================================================
# HRONOLOSKA VALIDACIJA
# =====================================================================

def select_configuration(
    train_targets,
    train_history,
    validation_targets,
    validation_history,
    interferometer
):

    statistics = fit_statistics(

        train_targets,

        train_history

    )

    best_configuration = None

    best_nll = math.inf

    all_scores = []

    for configuration in CONFIGURATIONS:

        model = build_quantum_model(

            statistics,

            configuration,

            interferometer

        )

        validation_nll = score_distribution(

            model,

            validation_history,

            validation_targets,

            use_quantum=True

        )

        all_scores.append(

            (
                configuration,
                validation_nll
            )

        )

        if validation_nll < best_nll:

            best_nll = validation_nll

            best_configuration = configuration

    require(
        best_configuration is not None,
        "Validacija nije izabrala parametre."
    )

    return (
        best_configuration,
        best_nll,
        all_scores
    )


# =====================================================================
# INTERNE MATEMATICKE PROVERE
# =====================================================================

def check_quantum_interference(
    interferometer
):

    path_a = np.array(

        [
            0.03,
            0.11,
            0.19,
            0.27,
            0.38,
            0.56,
            0.73,
            0.91
        ],

        dtype=np.float64

    )

    path_b = np.array(

        [
            0.81,
            0.67,
            0.49,
            0.36,
            0.23,
            0.17,
            0.09,
            0.04
        ],

        dtype=np.float64

    )

    angles = (

        0.0,

        math.pi / 8.0,

        math.pi / 4.0,

        math.pi / 2.0

    )

    for angle in angles:

        quantum = interferometer.evolve(

            path_a,

            path_b,

            angle

        )

        c = math.cos(angle)
        s = math.sin(angle)

        yes_amplitude = (

            c * np.sqrt(path_a) +

            s * np.sqrt(path_b)

        )

        no_amplitude = (

            c * np.sqrt(1.0 - path_a) +

            s * np.sqrt(1.0 - path_b)

        )

        expected = (

            yes_amplitude ** 2

        ) / (

            yes_amplitude ** 2 +

            no_amplitude ** 2

        )

        require(
            np.allclose(
                quantum,
                expected,
                atol=1.0e-10,
                rtol=0.0
            ),
            "Qiskit interferencija ne odgovara analitickom resenju."
        )

    equal_paths = interferometer.evolve(

        path_a,

        path_a,

        math.pi / 4.0

    )

    require(
        np.allclose(
            equal_paths,
            path_a,
            atol=1.0e-10,
            rtol=0.0
        ),
        "Identicne putanje menjaju raspodelu."
    )

    boundary_a = np.array(
        [0, 1, 0, 1, 0, 1, 0, 1],
        dtype=np.float64
    )

    boundary_b = 1.0 - boundary_a

    boundary_result = interferometer.evolve(

        boundary_a,

        boundary_b,

        math.pi / 4.0

    )

    require(
        np.allclose(
            boundary_result,
            0.5,
            atol=1.0e-10,
            rtol=0.0
        ),
        "Pogresna interferencija granicnih odgovora."
    )


def check_information_gain():

    first = np.array(

        [0, 0, 1, 1, 0, 0, 1, 1],

        dtype=np.uint8

    )

    second = np.array(

        [0, 1, 0, 1, 0, 1, 0, 1],

        dtype=np.uint8

    )

    targets = first[:, None]

    history = np.column_stack(
        (first, second)
    )

    contexts = np.zeros(
        len(first),
        dtype=np.int64
    )

    information = conditional_information_matrix(

        targets,

        history,

        contexts

    )

    require(
        abs(
            information[0, 0] -
            math.log(2.0)
        ) < 1.0e-12,
        "Pogresna vrednost uzajamne informacije."
    )

    require(
        abs(information[0, 1]) < 1.0e-12,
        "Nezavisna pitanja imaju informacioni dobitak."
    )


def check_history_causality():

    sample = np.zeros(
        (24, N_NUMBERS),
        dtype=np.uint8
    )

    for row in range(len(sample)):

        indices = (

            np.arange(DRAW_SIZE) +

            3 * row

        ) % N_NUMBERS

        sample[row, indices] = 1

    original, _ = build_historical_questions(
        sample
    )

    changed = sample.copy()

    changed[12:] = np.roll(
        changed[12:],
        shift=5,
        axis=1
    )

    modified, _ = build_historical_questions(
        changed
    )

    require(
        np.array_equal(
            original[:13],
            modified[:13]
        ),
        "Buduci rezultat ulazi u istorijska pitanja."
    )

    require(
        np.array_equal(
            original[1:, :N_NUMBERS],
            sample
        ),
        "Pogresno poravnanje prethodnog kola."
    )


def check_distribution_and_map():

    width = 10

    cardinality = 5

    maximum_allowed = 4

    order = np.array(

        [5, 1, 7, 0, 9, 4, 3, 8, 2, 6],

        dtype=np.int64

    )

    probabilities = np.empty(
        (width, N_CONTEXTS),
        dtype=np.float64
    )

    for position in range(width):

        original_number = int(order[position])

        for context in range(N_CONTEXTS):

            if original_number < 5:

                value = (
                    0.84 +
                    0.02 * context
                )

            else:

                value = (
                    0.07 +
                    0.015 * context +
                    0.005 * position
                )

            probabilities[position, context] = value

    total_mass = 0.0

    cardinality_mass = 0.0

    best_score = -math.inf

    best_mask = None

    # Egzaktna enumeracija malog kontrolnog prostora.

    for mask in range(1 << width):

        score = mask_log_probability(

            probabilities,

            order,

            mask

        )

        mass = math.exp(score)

        total_mass += mass

        if mask.bit_count() != cardinality:

            continue

        cardinality_mass += mass

        if first_forbidden_run(

            mask,

            width,

            maximum_allowed

        ):

            continue

        if (
            score > best_score or
            (
                score == best_score and
                (
                    best_mask is None or
                    mask < best_mask
                )
            )
        ):

            best_score = score
            best_mask = mask

    require(
        abs(total_mass - 1.0) < 1.0e-10,
        "Ukupna raspodela nije normalizovana."
    )

    dp_mass = float(

        exact_cardinality_mass(

            probabilities[None, :, :],

            cardinality

        )[0]

    )

    require(
        abs(dp_mass - cardinality_mass) < 1.0e-10,
        "DP normalizacija se ne slaze sa enumeracijom."
    )

    solution, _ = exact_constrained_map(

        probabilities,

        order,

        cardinality,

        maximum_allowed

    )

    require(
        abs(
            solution.log_probability -
            best_score
        ) < 1.0e-10,
        "Globalni MAP se ne slaze sa enumeracijom."
    )

    require(
        first_forbidden_run(
            solution.mask,
            width,
            maximum_allowed
        ) == 0,
        "MAP sadrzi zabranjeni niz."
    )

    # Provera svih kardinaliteta.

    masses = []

    for k in range(width + 1):

        value = exact_cardinality_mass(

            probabilities[None, :, :],

            k

        )[0]

        masses.append(float(value))

    require(
        abs(sum(masses) - 1.0) < 1.0e-10,
        "Zbir masa svih kardinaliteta nije jedan."
    )


def check_boundary_distributions():

    width = 7

    zeros = np.zeros(
        (1, width, N_CONTEXTS),
        dtype=np.float64
    )

    ones = np.ones_like(zeros)

    mass_zero = exact_cardinality_mass(
        zeros,
        0
    )[0]

    mass_full = exact_cardinality_mass(
        ones,
        width
    )[0]

    impossible = exact_cardinality_mass(
        zeros,
        width
    )[0]

    require(
        abs(mass_zero - 1.0) < 1.0e-12,
        "Neispravan granicni slucaj bez DA."
    )

    require(
        abs(mass_full - 1.0) < 1.0e-12,
        "Neispravan granicni slucaj svih DA."
    )

    require(
        abs(impossible) < 1.0e-12,
        "Nemoguc dogadjaj ima nenultu masu."
    )


def run_internal_checks(
    interferometer
):

    check_quantum_interference(
        interferometer
    )

    check_information_gain()

    check_history_causality()

    check_distribution_and_map()

    check_boundary_distributions()


# =====================================================================
# REZULTATI
# =====================================================================

@dataclass
class DatasetResult:

    path: Path

    row_count: int

    validation_nll: float

    test_nll: float

    reference_test_nll: float

    prediction: NextPrediction

    data_signature: str

    model_signature: str


def make_signature(*arrays):

    digest = hashlib.sha256()

    for array in arrays:

        contiguous = np.ascontiguousarray(array)

        digest.update(
            str(contiguous.shape).encode("ascii")
        )

        digest.update(
            contiguous.tobytes()
        )

    return digest.hexdigest()


# =====================================================================
# JEDAN CSV
# =====================================================================

def process_dataset(
    path,
    interferometer
):

    print()
    print(path.name)

    draws = load_csv(path)

    encoded = encode_draws(draws)

    historical_questions, descriptions = (
        build_historical_questions(
            encoded
        )
    )

    n = len(encoded)

    # Koristimo svaki raspolozivi istorijski prelaz.
    #
    # Ulaz za red t:
    #     kola 0 ... t-1
    #
    # Cilj:
    #     kolo t
    #
    # NEXT:
    #     sva kola 0 ... n-1

    targets = encoded[1:]

    history = historical_questions[1:n]

    next_history = historical_questions[n]

    transitions = len(targets)

    train_end = int(
        transitions * TRAIN_FRACTION
    )

    validation_end = int(

        transitions *

        (
            TRAIN_FRACTION +
            VALIDATION_FRACTION
        )

    )

    require(
        0 < train_end < validation_end < transitions,
        "Neispravna hronoloska podela."
    )

    train_targets = targets[:train_end]

    train_history = history[:train_end]

    validation_targets = targets[
        train_end:validation_end
    ]

    validation_history = history[
        train_end:validation_end
    ]

    test_targets = targets[
        validation_end:
    ]

    test_history = history[
        validation_end:
    ]

    # -----------------------------------------------------------------
    # 1. HRONOLOSKA VALIDACIJA
    # -----------------------------------------------------------------

    (
        configuration,
        validation_nll,
        all_validation_scores
    ) = select_configuration(

        train_targets,

        train_history,

        validation_targets,

        validation_history,

        interferometer

    )

    print(
        f"VALIDACIJA | NLL {validation_nll:.8f}"
    )

    # -----------------------------------------------------------------
    # 2. NEZAVISNI TEST
    # -----------------------------------------------------------------
    #
    # Ponovno ucenje strukture pitanja samo na treningu
    # i validaciji. Test ne ucestvuje u izboru parametara.
    #
    # Za svaki test primer istorijska pitanja koriste
    # iskljucivo prethodno poznata kola.
    #
    # -----------------------------------------------------------------

    test_statistics = fit_statistics(

        targets[:validation_end],

        history[:validation_end]

    )

    test_model = build_quantum_model(

        test_statistics,

        configuration,

        interferometer

    )

    test_nll = score_distribution(

        test_model,

        test_history,

        test_targets,

        use_quantum=True

    )

    reference_test_nll = score_distribution(

        test_model,

        test_history,

        test_targets,

        use_quantum=False

    )

    print(
        f"TEST       | NLL {test_nll:.8f}"
    )

    # -----------------------------------------------------------------
    # 3. ZAVRSNO UCENJE
    # -----------------------------------------------------------------
    #
    # Svi raspolozivi istorijski prelazi.
    #
    # Ponovo se uce:
    #
    #     redosled pitanja
    #     izbor istorijskih pitanja
    #     uslovne raspodele
    #     kvantne amplitude
    #
    # -----------------------------------------------------------------

    final_statistics = fit_statistics(

        targets,

        history

    )

    final_model = build_quantum_model(

        final_statistics,

        configuration,

        interferometer

    )

    # -----------------------------------------------------------------
    # 4. NEXT
    # -----------------------------------------------------------------

    next_prediction = predict_next(

        final_model,

        next_history

    )

    print(
        "NEXT       | "
        + format_combination(
            next_prediction.combination
        )
    )

    # -----------------------------------------------------------------
    # DETALJNA DIJAGNOSTIKA
    # -----------------------------------------------------------------

    if DETAILS:

        print()

        print(
            f"Istorijska kola: {n}"
        )

        print(
            f"Istorijski prelazi: {transitions}"
        )

        print(
            f"Trening: {train_end}"
        )

        print(
            f"Validacija: {validation_end - train_end}"
        )

        print(
            f"Test: {transitions - validation_end}"
        )

        print(
            f"Broj istorijskih pitanja: "
            f"{historical_questions.shape[1]}"
        )

        print(
            f"Context strength: "
            f"{configuration.context_strength}"
        )

        print(
            f"History strength: "
            f"{configuration.history_strength}"
        )

        print(
            f"Interference angle: "
            f"{configuration.interference_angle:.10f}"
        )

        print(
            f"Test bez interferencije: "
            f"{reference_test_nll:.10f}"
        )

        print(
            f"Test razlika NLL: "
            f"{reference_test_nll - test_nll:+.10f}"
        )

        print(
            f"NEXT Z7: "
            f"{next_prediction.normalizer:.12f}"
        )

        print(
            f"NEXT log P: "
            f"{next_prediction.log_probability:.12f}"
        )

        print(
            f"MAP podproblemi: "
            f"{next_prediction.expanded_nodes}"
        )

        print()

        print("REDOSLED WHEELER PITANJA")

        print()

        structure = final_model.structure

        for position in range(N_NUMBERS):

            number = int(
                structure.order[position]
            ) + 1

            question_index = int(
                structure.history_indices[position]
            )

            window, historical_number = (
                descriptions[question_index]
            )

            gain = float(
                structure.information_gain[position]
            )

            print(

                f"{position + 1:02d} | "

                f"Broj {number:02d} | "

                f"Istorija {historical_number:02d} | "

                f"L={window:02d} | "

                f"IG={gain:.8f}"

            )

        print()

        print("VALIDACIONI PARAMETRI")

        for candidate, score in all_validation_scores:

            print(

                f"C={candidate.context_strength:7.1f} | "

                f"H={candidate.history_strength:7.1f} | "

                f"A={candidate.interference_angle:.6f} | "

                f"NLL={score:.10f}"

            )

    data_signature = make_signature(
        encoded
    )

    model_signature = make_signature(

        final_model.structure.order,

        final_model.structure.history_indices,

        final_model.quantum_probabilities,

        next_prediction.probabilities

    )

    return DatasetResult(

        path=path,

        row_count=n,

        validation_nll=validation_nll,

        test_nll=test_nll,

        reference_test_nll=reference_test_nll,

        prediction=next_prediction,

        data_signature=data_signature,

        model_signature=model_signature

    )


# =====================================================================
# PROVERA ISTIH NEXT REZULTATA
# =====================================================================

def verify_duplicate_predictions(results):

    for first, second in itertools.combinations(
        results,
        2
    ):

        first_prediction = first.prediction

        second_prediction = second.prediction

        if (
            first_prediction.combination !=
            second_prediction.combination
        ):

            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)

        print(second.path.name)

        if first.data_signature == second.data_signature:

            print(
                "Upozorenje: identicni ulazni podaci."
            )

            continue

        if first.model_signature == second.model_signature:

            print(
                "Upozorenje: razliciti ulazi daju identican model."
            )

            continue

        first_recheck, _ = exact_constrained_map(

            first_prediction.probabilities,

            first_prediction.order,

            DRAW_SIZE,

            MAX_CONSECUTIVE

        )

        second_recheck, _ = exact_constrained_map(

            second_prediction.probabilities,

            second_prediction.order,

            DRAW_SIZE,

            MAX_CONSECUTIVE

        )

        first_combination = mask_to_combination(

            first_recheck.mask,

            N_NUMBERS

        )

        second_combination = mask_to_combination(

            second_recheck.mask,

            N_NUMBERS

        )

        require(
            first_combination ==
            first_prediction.combination,
            "Prvi MAP rezultat nije ponovljiv."
        )

        require(
            second_combination ==
            second_prediction.combination,
            "Drugi MAP rezultat nije ponovljiv."
        )

        first_span = float(

            np.ptp(
                first_prediction.probabilities
            )

        )

        second_span = float(

            np.ptp(
                second_prediction.probabilities
            )

        )

        if (
            first_span < 1.0e-12 or
            second_span < 1.0e-12
        ):

            print(
                "Upozorenje: skoro konstantna raspodela odgovora."
            )

        else:

            print(
                "Razliciti nauceni modeli daju isti MAP maksimum."
            )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)

    print("Quantum Wheeler It From Bit V1")

    print("Adaptive Binary Questions | Information Gain")

    print("Qiskit 5 Qubits | Quantum Answer Interference")

    print("Exact Cardinality Distribution | Exact Global MAP")

    print(LINE)

    interferometer = WheelerInterferometer()

    if RUN_INTERNAL_CHECKS:

        run_internal_checks(
            interferometer
        )

    results = []

    for path in FILES:

        result = process_dataset(

            path,

            interferometer

        )

        results.append(result)

    verify_duplicate_predictions(
        results
    )

    print()

    print(LINE)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Wheeler It From Bit V1
Adaptive Binary Questions | Information Gain
Qiskit 5 Qubits | Quantum Answer Interference
Exact Cardinality Distribution | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.59804374
TEST       | NLL 16.60166503
NEXT       | 08 11 23 25 26 34 35

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.58936653
TEST       | NLL 16.60116517
NEXT       | 08 16 23 29 33 37 38

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.59573847
TEST       | NLL 16.57215536
NEXT       | 08 11 18 25 26 29 34

==================================================================
"""



"""
John Archibald Wheeler — It from Bit.

Wheelerov princip da se informacija gradi kroz binarna pitanja sa odgovorima DA/NE. 

Za NEXT:
- Adaptivno učenje binarnih pitanja iz prethodnih kola.
- Izbor pitanja prema informacionom dobitku.
- Qiskit superpoziciju i interferenciju mogućih odgovora.
- Rekonstrukciju zajedničke kombinacije sedam brojeva iz kvantnih amplituda.
Hronološki proveravam koliko ovakav pristup doprinosi predikciji.


Svako pitanje će glasiti „Da li broj pripada sledećoj sedmorki?“ 
Model uči redosled pitanja i za svako bira jedno pitanje o prethodnim kolima. 
Qiskit spoja dve procene odgovora, a dekoder traži najverovatniju dozvoljenu sedmorku.


Wheelerovu ideju „It from Bit” primenjujem kroz 39 adaptivno raspoređenih binarnih pitanja.
- Redosled pitanja uči se informacionim dobitkom.
- Svako pitanje koristi prethodne odgovore i posebno izabranu istorijsku informaciju.
- Qiskit simulira interferenciju dve naučene procene odgovora.
- Zajednička raspodela uslovljava se na tačno sedam potvrdnih odgovora.
- Egzaktna pretraga pronalazi najverovatniju dozvoljenu kombinaciju.
Matematička adaptacija Wheelerove ideje. 
Kvantne amplitude direktno određuju prediktivnu raspodelu. 
Ugrađene provere izvršavaju se pri pokretanju.
"""
