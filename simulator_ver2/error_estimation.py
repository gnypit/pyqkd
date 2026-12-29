import random

import numpy as np


def naive_error(alice_key, bob_key, publication_probability):
    """
    Originally I've been testing algorithm on short strings, i.e. up to 20 bits in original Alice's message.
    Sifted keys were therefore too short for publication of any parts of them for error estimation.

    A refined estimation is based on two subsets: one of the sifted key and the other on the bits originating from
    measurements with different basis (Alice's and Bob's). First we present the 'naive' estimation.

    Let's randomly publish subsets of bits of matching positions in the sifted keys strings. Then we count how many
    bits differ between these two strings, divide this by their length and get a naive estimator of the total error
    rate (between error correction algorithm, i.e. CASCADE).

    As a result of this function we return the naive estimator and Alice's & Bob's keys without published bits.
    """
    alice_published_bits = []
    alice_key_after_error_estimation = []
    bob_published_bits = []
    bob_key_after_error_estimation = []

    naive_error_estimate = 0

    for index in range(len(alice_key)):  # could be bob_key as well
        if random.uniform(0, 1) <= publication_probability:
            alice_bit = alice_key[index]
            bob_bit = bob_key[index]

            """First we add those bits to strings meant for publication"""
            alice_published_bits.append(alice_bit)
            bob_published_bits.append(bob_bit)

            """Now for the estimation of the error:"""
            if alice_bit != bob_bit:
                naive_error_estimate += 1
        else:  # if a bit wasn't published, we reuse it in the sifted key
            alice_key_after_error_estimation.append(alice_key[index])
            bob_key_after_error_estimation.append(bob_key[index])

    try:
        naive_error_estimate = naive_error_estimate / len(alice_published_bits)
    except ZeroDivisionError:
        naive_error_estimate = 0  # this will obviously be false, but easy to notice and work on in genalqkd.py

    """At this point we count the number of bits exchanged between Alice and Bob via the public channel,
    for future estimation of the computational cost."""

    no_published_bits = len(alice_published_bits) + len(bob_published_bits)

    results = {
        'error estimator': naive_error_estimate,
        'alice key': alice_key_after_error_estimation,
        'bob key': bob_key_after_error_estimation,
        'number of published bits': no_published_bits
    }

    return results


def refined_average_error(rect_prob, rect_pub_prob, diag_pub_prob,
                          alice_bits, bob_bits, basis):
    """In the refined error analysis for simplicity we DO NOT divide raw keys into two separate strings (by the basis).
    Instead, we create two lists - alice_key & bob_key - containing the bits unused for error estimation in their
    original order. As for the others, chosen with probability rect_pub_prob & diag_pub_prob, respectively, we count
    them as 'published' and additionally count an error if they differ from each other, then combine per-basis error
    rates into the biased-basis average error estimator (Lo, Chau, Ardehali, 2004).
    """
    alice_arr = np.asarray(alice_bits)
    bob_arr = np.asarray(bob_bits)
    basis_arr = np.asarray(basis)
    length = len(basis_arr)

    if len(alice_arr) != length or len(bob_arr) != length:
        raise ValueError("alice_bits, bob_bits, and basis must have the same length.")

    """Vectorize generation of random publication decision"""
    random_vals = np.random.uniform(0, 1, length)

    """Separate indices by basis"""
    rect_indices = np.where(basis_arr == 0)[0]
    diag_indices = np.where(basis_arr == 1)[0]

    """Determine which rectilinear and diagonal bits are published"""
    rect_published = rect_indices[random_vals[rect_indices] < rect_pub_prob]
    diag_published = diag_indices[random_vals[diag_indices] < diag_pub_prob]

    """Count errors and published bits for rectilinear and diagonal bases"""
    rect_pub_len = len(rect_published)
    diag_pub_len = len(diag_published)

    """Error calculations, with safe handling for division by zero"""
    rect_error = (
        float(np.sum(alice_arr[rect_published] != bob_arr[rect_published])) / rect_pub_len
        if rect_pub_len > 0 else 0.0
    )
    diag_error = (
        float(np.sum(alice_arr[diag_published] != bob_arr[diag_published])) / diag_pub_len
        if diag_pub_len > 0 else 0.0
    )

    """Now, given that measurements in the rectilinear basis were not necessarily with the same probability 
    as those in the diagonal basis, we need a more complicated formula for the 'average error estimate' 
    (Lo, Chau, Ardehali, 2004).
    """
    p = rect_prob
    e1 = rect_error
    e2 = diag_error
    denom = p ** 2 + (1 - p) ** 2
    e = float((p ** 2 * e1 + (1 - p) ** 2 * e2) / denom) if denom > 0 else 0.0

    """Collect non-published bits for keys in their original order"""
    published_mask = np.zeros(length, dtype=bool)
    published_mask[rect_published] = True
    published_mask[diag_published] = True
    unused_indices = np.where(((basis_arr == 0) | (basis_arr == 1)) & ~published_mask)[0]

    alice_key = alice_arr[unused_indices].tolist()
    bob_key = bob_arr[unused_indices].tolist()

    results = {
        'error estimator': e,
        'alice key': alice_key,
        'bob key': bob_key,
        'number of published bits': int(rect_pub_len + diag_pub_len)
    }

    return results
