#!/usr/bin/env python3
"""
Test script for Neuro-Symbolic Theft Detection System v1.4

Tests all three major fixes:
1. False person detection filtering
2. Car movement detection
3. Confidence removal
"""

import sys
import os

def test_person_validation():
    """Test 1: Person shape validation"""
    print("\n" + "="*60)
    print("TEST 1: Person Shape Validation")
    print("="*60)
    
    from pruning import SpatioTemporalPruner, Track
    pruner = SpatioTemporalPruner()
    
    # Create a track that looks like a mailbox (wrong aspect ratio)
    mailbox_track = Track(
        track_id=1,
        class_id=0,
        class_name='person',
        bbox=[100, 100, 150, 400],  # Aspect ratio 6.0
        center=(125, 250),
        frame=0
    )
    
    # Create a track that looks like a real person
    person_track = Track(
        track_id=2,
        class_id=0,
        class_name='person',
        bbox=[200, 100, 280, 280],  # Aspect ratio 2.3
        center=(240, 190),
        frame=0
    )
    
    mailbox_valid = pruner._validate_person_detection(mailbox_track)
    person_valid = pruner._validate_person_detection(person_track)
    
    print(f"Mailbox (aspect 6.0): {'REJECTED ✓' if not mailbox_valid else 'ACCEPTED ✗'}")
    print(f"Person (aspect 2.3):  {'ACCEPTED ✓' if person_valid else 'REJECTED ✗'}")
    
    if not mailbox_valid and person_valid:
        print("\n✅ TEST PASSED")
        return True
    else:
        print("\n❌ TEST FAILED")
        return False


def test_movement_tracking():
    """Test 2: Initial position and movement tracking"""
    print("\n" + "="*60)
    print("TEST 2: Movement from Origin Detection")
    print("="*60)
    
    from scene_graph import SceneGraphGenerator
    scene_graph = SceneGraphGenerator()
    
    tracks_parked = {
        1: {
            'track_id': 1,
            'class_name': 'car',
            'center': (300, 400),
            'is_moving': False,
            'bbox': [280, 380, 320, 420]
        }
    }
    
    tracks_moved = {
        1: {
            'track_id': 1,
            'class_name': 'car',
            'center': (350, 400),
            'is_moving': True,
            'bbox': [330, 380, 370, 420]
        }
    }
    
    facts1 = scene_graph.extract_facts(tracks_parked, 1)
    facts2 = scene_graph.extract_facts(tracks_parked, 2)
    facts3 = scene_graph.extract_facts(tracks_moved, 10)
    
    has_movement = any('moved_from_origin' in fact for fact in facts3)
    
    print(f"Frame 1-2: Car parked at (300, 400)")
    print(f"Frame 10:  Car at (350, 400) - moved 50px")
    print(f"Movement detected: {'YES ✓' if has_movement else 'NO ✗'}")
    
    if has_movement:
        print("\n✅ TEST PASSED")
        return True
    else:
        print("\n❌ TEST FAILED")
        return False


def test_confidence_removal():
    """Test 3: Confidence removed from anomalies"""
    print("\n" + "="*60)
    print("TEST 3: Confidence Removal")
    print("="*60)
    
    from scene_graph import PrologReasoner
    reasoner = PrologReasoner()
    
    facts = [
        "exists('person', 1, 100)",
        "exists('car', 2, 100)",
        "near(1, 2, 150.0)",
        "moving(2)"
    ]
    
    anomalies = reasoner.detect_anomalies(facts)
    
    has_confidence = any('confidence' in a for a in anomalies)
    
    print(f"Anomalies detected: {len(anomalies)}")
    if anomalies:
        print(f"Sample: {anomalies[0]}")
    print(f"Contains confidence: {'YES ✗' if has_confidence else 'NO ✓'}")
    
    if not has_confidence:
        print("\n✅ TEST PASSED")
        return True
    else:
        print("\n❌ TEST FAILED")
        return False


def run_all_tests():
    """Run all tests"""
    print("="*60)
    print("SYSTEM TEST SUITE v1.4")
    print("="*60)
    
    results = [
        ('Person Validation', test_person_validation()),
        ('Movement Tracking', test_movement_tracking()),
        ('Confidence Removal', test_confidence_removal())
    ]
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    for name, result in results:
        print(f"{name:25} {'✅ PASS' if result else '❌ FAIL'}")
    
    passed = sum(r for _, r in results)
    print(f"\nTotal: {passed}/{len(results)} passed")
    print("="*60)
    
    return passed == len(results)


if __name__ == '__main__':
    success = run_all_tests()
    
    if success:
        print("\n🎉 All tests passed! System ready.")
    else:
        print("\n⚠️  Some tests failed.")
    
    print("\nNext: python gluecode.py")
    sys.exit(0 if success else 1)
