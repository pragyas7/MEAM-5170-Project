;; Mobile base + grasp/push arm on a waypoint graph with headings.
;; Needs :conditional-effects (held objects ride along with the base).
;; pyperplan does not support conditional effects; use your own validator (or VAL / Fast Downward).
(define (domain mobile-grasp-push)
  (:requirements :strips :typing :negative-preconditions :existential-preconditions :conditional-effects)
  (:types loc heading obj arm-config door)
  (:constants north east south west - heading
              stowed extended-low - arm-config)

  (:predicates
    ;; fluents
    (robot-at ?l - loc)
    (facing ?h - heading)
    (arm-at ?c - arm-config)
    (hand-open)
    (hand-closed)
    (holding ?o - obj)
    (obj-at ?o - obj ?l - loc)       ; same loc as the robot = in contact range
    (door-closed ?d - door)          ; optional hinged door blocking a doorway edge
    (door-open ?d - door)
    ;; static facts
    (edge ?a ?b - loc ?h - heading)  ; travelling a -> b goes in compass direction ?h
    (opposite ?h1 ?h2 - heading)
    (door-between ?d - door ?a ?b - loc)
    (no-turn ?l - loc)               ; robot cannot rotate in place here (derived from geometry)
    (narrow ?a ?b - loc)             ; optional label on thin edges (only when revealed)
    (heavy ?o - obj) (light ?o - obj) (slippery ?o - obj) (fragile ?o - obj))

  ;; Rotate in place (cw/ccw is chosen by the optimizer). Impossible at no-turn waypoints.
  (:action turn
    :parameters (?l - loc ?h1 ?h2 - heading)
    :precondition (and (robot-at ?l) (facing ?h1) (not (no-turn ?l)))
    :effect (and (not (facing ?h1)) (facing ?h2)))

  ;; Drive along the edge in the facing direction. Held objects ride along.
  (:action drive-forward
    :parameters (?a ?b - loc ?h - heading)
    :precondition (and (robot-at ?a) (facing ?h) (edge ?a ?b ?h)
                       (not (exists (?d - door) (and (door-between ?d ?a ?b) (door-closed ?d)))))
    :effect (and (not (robot-at ?a)) (robot-at ?b)
                 (forall (?o - obj)
                   (when (holding ?o)
                     (and (not (obj-at ?o ?a)) (obj-at ?o ?b))))))

  ;; Drive along the edge opposite to the facing direction; heading is unchanged.
  (:action drive-backward
    :parameters (?a ?b - loc ?h - heading ?g - heading)
    :precondition (and (robot-at ?a) (facing ?h) (opposite ?h ?g) (edge ?a ?b ?g)
                       (not (exists (?d - door) (and (door-between ?d ?a ?b) (door-closed ?d)))))
    :effect (and (not (robot-at ?a)) (robot-at ?b)
                 (forall (?o - obj)
                   (when (holding ?o)
                     (and (not (obj-at ?o ?a)) (obj-at ?o ?b))))))

  (:action open-door
    :parameters (?d - door ?a ?b - loc ?h - heading)
    :precondition (and (robot-at ?a) (facing ?h) (edge ?a ?b ?h)
                       (door-between ?d ?a ?b) (door-closed ?d) (hand-open))
    :effect (and (door-open ?d) (not (door-closed ?d))))

  (:action move-arm
    :parameters (?c1 ?c2 - arm-config)
    :precondition (arm-at ?c1)
    :effect (and (not (arm-at ?c1)) (arm-at ?c2)))

  (:action close-hand
    :parameters ()
    :precondition (hand-open)
    :effect (and (hand-closed) (not (hand-open))))

  ;; Also releases whatever is held; the object stays where the robot is.
  (:action open-hand
    :parameters ()
    :precondition (hand-closed)
    :effect (and (hand-open) (not (hand-closed))
                 (forall (?o - obj) (when (holding ?o) (not (holding ?o))))))

  (:action grasp
    :parameters (?o - obj ?l - loc)
    :precondition (and (robot-at ?l) (obj-at ?o ?l) (hand-open) (arm-at extended-low))
    :effect (and (holding ?o) (hand-closed) (not (hand-open))))

  ;; Push an object ahead of the robot (no grasp). Hand must be closed, arm low.
  (:action push
    :parameters (?o - obj ?a ?b - loc ?h - heading)
    :precondition (and (robot-at ?a) (obj-at ?o ?a) (facing ?h) (edge ?a ?b ?h)
                       (not (exists (?d - door) (and (door-between ?d ?a ?b) (door-closed ?d))))
                       (arm-at extended-low) (hand-closed) (not (holding ?o)))
    :effect (and (not (robot-at ?a)) (robot-at ?b)
                 (not (obj-at ?o ?a)) (obj-at ?o ?b)
                 (forall (?x - obj)
                   (when (holding ?x)
                     (and (not (obj-at ?x ?a)) (obj-at ?x ?b))))))
)
