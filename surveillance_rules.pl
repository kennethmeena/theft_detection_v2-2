% ========================================================================
% Surveillance Rules for Neuro-Symbolic Theft Detection  (v2.0)
% ========================================================================
% Every rule in this file is queried each frame by PrologReasoner
% (scene_graph.py), and has a line-for-line Python mirror in
% PythonRuleEngine. tests/test_parity.py checks the two give identical
% results. Scores per rule live in rule_weights.py.
%
% Facts asserted by Python each frame (all retracted before the next frame):
%   current_frame(F)
%   exists(Class, ID, F)                 every validated track
%   moving(ID) / stationary(ID)          motion state
%   was_static(ID)                       ID has been at rest for >= N frames at some point
%   near(ID1, ID2, Gap)                  box gap <= near threshold (both directions)
%   contact(ID1, ID2)                    box gap <= contact threshold (both directions)
%   moved_from_origin(ID, D)             static object now D px from where it rested
%   was_near_recently(P, O)              person P was near O within the last W frames
%   disappeared(Class, ID, F)            emitted ONCE, on the frame a valuable track is lost
%                                        (not when it leaves through the frame border)
%   was_near_before_disappearance(P, O)  emitted with disappeared/3
%   teleported(ID, F)                    a static valuable vanished and a same-class
%                                        object appeared far away (emitted once)
% ========================================================================

:- dynamic current_frame/1.
:- dynamic exists/3.
:- dynamic moving/1.
:- dynamic stationary/1.
:- dynamic was_static/1.
:- dynamic near/3.
:- dynamic contact/2.
:- dynamic moved_from_origin/2.
:- dynamic was_near_recently/2.
:- dynamic disappeared/3.
:- dynamic was_near_before_disappearance/2.
:- dynamic teleported/2.

% ------------------------------------------------------------------------
% Helpers
% ------------------------------------------------------------------------
valuable_class('backpack').
valuable_class('handbag').
valuable_class('laptop').
valuable_class('tv').
valuable_class('cell phone').
valuable_class('car').

portable_class(C) :- valuable_class(C), C \== 'car'.

is_person(ID)        :- exists('person', ID, _).
is_valuable(ID, C)   :- exists(C, ID, _), valuable_class(C).
is_portable(ID, C)   :- exists(C, ID, _), portable_class(C).

% ------------------------------------------------------------------------
% Portable-object theft
% ------------------------------------------------------------------------

% A person is near an object that had been at rest and is now moving.
theft(P, O, F) :-
    current_frame(F),
    is_person(P),
    is_portable(O, _),
    near(P, O, _),
    moving(O),
    was_static(O).

% Same, with the person's box touching/overlapping the object's box.
contact_theft(P, O, F) :-
    current_frame(F),
    is_person(P),
    is_portable(O, _),
    contact(P, O),
    moving(O),
    was_static(O).

% A resting object has been displaced from its origin after a person was near it.
theft_by_movement(P, O, F) :-
    current_frame(F),
    is_portable(O, _),
    was_static(O),
    moved_from_origin(O, _),
    was_near_recently(P, O).

% A resting valuable vanished (inside the frame) after a person was near it.
theft_by_disappearance(P, O, F) :-
    disappeared(C, O, F),
    valuable_class(C),
    was_static(O),
    was_near_before_disappearance(P, O).

% A resting valuable vanished and the same class re-appeared far away.
theft_by_teleport(O, F) :-
    teleported(O, F),
    is_valuable(O, _).

% A person near two or more resting valuables that are now moving.
multiple_objects_stolen(P, F) :-
    current_frame(F),
    is_person(P),
    is_portable(O1, _),
    is_portable(O2, _),
    O1 @< O2,
    near(P, O1, _), near(P, O2, _),
    moving(O1), moving(O2),
    was_static(O1), was_static(O2).

% Weak graded prior: a person near a portable valuable (TVs excluded).
suspicious_proximity(P, O, F) :-
    current_frame(F),
    is_person(P),
    is_portable(O, C),
    C \== 'tv',
    near(P, O, _).

% ------------------------------------------------------------------------
% Vehicles
% ------------------------------------------------------------------------

% A previously parked car starts moving while a person is near it.
car_theft(P, Car, F) :-
    current_frame(F),
    is_person(P),
    exists('car', Car, _),
    near(P, Car, _),
    moving(Car),
    was_static(Car).

% A person in contact with a parked car (weak signal).
car_break_in(P, Car, F) :-
    current_frame(F),
    is_person(P),
    exists('car', Car, _),
    contact(P, Car),
    stationary(Car),
    was_static(Car).
