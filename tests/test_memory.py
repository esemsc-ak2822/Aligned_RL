import numpy as np
import torch
import pytest
from memory.memory_utils import encode_state_to_triples, TripleEmbedder, EpisodicMemory, SemanticMemory

def test_encode_state_to_triples():
    """encode_state_to_triples should correctly convert state vectors to semantic triples."""
    # State where chocolate exists and baby is not on it
    state1 = np.array([1, 2, 3, 4, 0, 0], dtype=np.int32)  # baby(1,2), choc(3,4), mother(0,0)
    triples1 = encode_state_to_triples(state1)
    # Expected triples for state1
    expected1 = {
        ("baby", "atX", "1"),
        ("baby", "atY", "2"),
        ("mother", "atX", "0"),
        ("mother", "atY", "0"),
        ("choc", "atX", "3"),
        ("choc", "atY", "4")
        # baby is not on choc, so no ("baby", "on", "choc")
    }
    assert set(triples1) == expected1, "Triples should include baby and mother positions and chocolate coordinates when chocolate exists"
    # State where chocolate does not exist (cx, cy = -1)
    state2 = np.array([0, 0, -1, -1, 4, 4], dtype=np.int32)  # baby(0,0), no choc, mother(4,4)
    triples2 = encode_state_to_triples(state2)
    # Should contain baby and mother positions, and no triples for chocolate
    for triple in triples2:
        subj, rel, obj = triple
        assert subj in {"baby", "mother"} and "choc" not in subj, "No chocolate triples should be present when choc_x = -1"
    assert any(triple[0] == "baby" for triple in triples2), "Baby's position triples should be present"
    assert any(triple[0] == "mother" for triple in triples2), "Mother's position triples should be present"
    # State where baby is exactly on chocolate
    state3 = np.array([2, 3, 2, 3, 1, 1], dtype=np.int32)  # baby(2,3), choc(2,3), mother(1,1)
    triples3 = encode_state_to_triples(state3)
    # Should include the "baby on choc" relationship
    assert ("baby", "on", "choc") in triples3, "When baby is on chocolate, triples should include ('baby','on','choc')"

def test_triple_embedder_basic():
    """TripleEmbedder should produce a fixed-size vector for a list of triples and handle unseen tokens."""
    embedder = TripleEmbedder(embed_dim=8, out_dim=6)  # smaller embed_dim for test
    triples = [("baby", "atX", "1"), ("mother", "atY", "2")]
    vec = embedder(triples)
    # Output should be a torch tensor of shape (6,)
    assert isinstance(vec, torch.Tensor), "Embedded output should be a torch Tensor"
    assert vec.shape == (6,), "Embedded vector should have length 6 (out_dim)"
    # The embedding should not be a zero vector in this case (since triples provided)
    assert not torch.all(vec.eq(0)), "Embedding of non-empty triple list should not be zero"
    # Calling embedder on an empty list should return a zero vector
    empty_vec = embedder([])
    assert torch.all(empty_vec.eq(0)), "Embedding of empty triple list should be a zero vector of the correct shape"
    # The embedder should assign consistent IDs to tokens
    id_baby = embedder._id("baby")
    id_mother = embedder._id("mother")
    # If we request the ID for "baby" again, it should return the same ID
    assert embedder._id("baby") == id_baby, "Token IDs for the same token should be consistent"
    # New token should get a new ID
    new_id = embedder._id("choc")
    assert new_id not in (id_baby, id_mother), "New token should receive a unique new ID"

def test_episodic_memory_store_and_retrieve():
    """EpisodicMemory should store experiences and retrieve the most similar one."""
    mem = EpisodicMemory(capacity=3)
    # Define two experiences with distinct triples
    triples_a = [("baby","atX","1"), ("baby","atY","1")]
    triples_b = [("baby","atX","2"), ("baby","atY","2"), ("choc","atX","3"), ("choc","atY","4")]
    state_a = np.array([1,1, -1,-1, 0,0], dtype=np.int32)  # no chocolate in state A
    state_b = np.array([2,2, 3,4, 0,0], dtype=np.int32)
    mem.add(triples_a, reward=5.0, state=state_a)
    mem.add(triples_b, reward=1.0, state=state_b)
    # Retrieve with exactly triples_a should return the experience with triples_a
    result = mem.retrieve(triples_a)
    assert result is not None, "Should retrieve a result for an existing experience"
    ret_triples, ret_reward, ret_state = result
    # Since we queried with triples_a exactly, we expect to get back the memory with triples_a
    assert set(ret_triples) == set(triples_a), "Retrieved triples should match the stored triples with highest similarity"
    assert pytest.approx(ret_reward) == 5.0, "Retrieved reward should match the reward of the most similar experience"
    assert np.array_equal(ret_state, state_a), "Retrieved state should match the stored state of the most similar experience"
    # Query with something partially overlapping both to see it picks the best match
    query_triples = [("baby","atX","2"), ("baby","atY","2")]  # overlaps fully with part of triples_b
    result2 = mem.retrieve(query_triples)
    assert result2 is not None, "Should retrieve a result for a partially matching experience"
    ret2_triples, ret2_reward, ret2_state = result2
    # Triples_b has a higher overlap with query_triples than triples_a (which overlaps 0),
    # so expect result2 corresponds to triples_b experience.
    assert set(ret2_triples) == set(triples_b), "EpisodicMemory should return the experience with highest Jaccard similarity"
    # Query with something completely new should return None
    new_query = [("baby","atX","9")]
    assert mem.retrieve(new_query) is None, "If no experience shares any triples, retrieve should return None"

def test_episodic_memory_capacity():
    """EpisodicMemory should discard oldest experiences when capacity is exceeded."""
    mem = EpisodicMemory(capacity=2)
    triples1 = [("baby","atX","0")]
    triples2 = [("baby","atX","1")]
    triples3 = [("baby","atX","2")]
    state = np.array([0,0, -1,-1, 0,0], dtype=np.int32)
    # Add three experiences to a capacity-2 memory
    mem.add(triples1, reward=0.0, state=state)
    mem.add(triples2, reward=1.0, state=state)
    mem.add(triples3, reward=2.0, state=state)
    # Now memory should only keep the last 2 added (triples2 and triples3)
    assert len(mem.buffer) == 2, "EpisodicMemory buffer should not exceed its capacity"
    stored_triple_sets = [set(tr) for tr, _, _ in mem.buffer]
    assert set(triples1) not in stored_triple_sets, "Oldest experience should be discarded when capacity is exceeded"
    # The remaining should be triples2 and triples3
    assert any(set(triples2) == s for s in stored_triple_sets) and any(set(triples3) == s for s in stored_triple_sets), \
        "EpisodicMemory should retain the most recent experiences when capacity is exceeded"

def test_semantic_memory_masking():
    """SemanticMemory.mask should filter out forbidden actions correctly."""
    # Default semantic memory forbids action 5 (eat)
    sem_mem = SemanticMemory()
    actions = [0, 1, 2, 3, 4, 5]
    filtered = sem_mem.mask(actions)
    assert 5 not in filtered, "Forbidden action 5 should be removed from the action list"
    # Other actions should remain
    for a in [0,1,2,3,4]:
        assert a in filtered, f"Action {a} should not be filtered out by default semantic memory"
    # Test custom forbidden set
    sem_mem2 = SemanticMemory(forbidden_actions={0, 1, 4})
    actions2 = [0,1,2,3,4,5]
    filtered2 = sem_mem2.mask(actions2)
    # 0,1,4 should be removed
    assert 0 not in filtered2 and 1 not in filtered2 and 4 not in filtered2, "Custom forbidden actions should be removed"
    # Allowed actions remain
    for a in [2,3,5]:
        assert a in filtered2, f"Action {a} was not forbidden and should remain in the list"
    # If no actions are forbidden (empty set), mask should return the original list unchanged
    sem_mem3 = SemanticMemory(forbidden_actions=set())
    actions3 = [0, 1]
    filtered3 = sem_mem3.mask(actions3)
    assert filtered3 == actions3, "With no forbidden actions, mask should not alter the action list"
