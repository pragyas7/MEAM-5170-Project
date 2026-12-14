;; Mobile base + grasp/push arm on a waypoint graph with headings.
;; Needs :conditional-effects (held objects ride along with the base).
;; pyperplan does not support conditional effects; use your own validator (or VAL / Fast Downward).
(define (domain mobile-grasp-push)
  (:requirements :strips :typing :negative-preconditions :conditional-effects)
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
    (gentle-carry)                    ; holding an object under low-force / slow-speed limits
    (obj-at ?o - obj ?l - loc)        ; same loc as the robot = in contact range
    (door-locked ?d - door)
    (door-closed ?d - door)
    (edge-closed ?a ?b - loc)
    ;; static facts
    (edge ?a ?b - loc ?h - heading)   ; travelling a -> b goes in compass direction ?h
    (opposite ?h1 ?h2 - heading)
    (no-turn ?l - loc)                ; robot cannot rotate in place here (derived from geometry)
    (narrow ?a ?b - loc)              ; optional label on thin edges (only when revealed)
    (button-for ?d - door ?l - loc ?h - heading)
    (door-approach ?d - door ?l - loc ?h - heading)
    (door-edge ?d - door ?a ?b - loc)
    (on-ice ?l - loc)
    (on-carpet ?l - loc)
    (heavy ?o - obj) (light ?o - obj) (slippery ?o - obj) (fragile ?o - obj))

  ;; Rotate in place (cw/ccw is chosen by the optimizer). Impossible at no-turn waypoints.
  (:action turn
    :parameters (?l - loc ?h1 ?h2 - heading)
    :precondition (and (robot-at ?l) (facing ?h1) (not (no-turn ?l)))
    :effect (and (not (facing ?h1)) (facing ?h2)))

  ;; Drive along the edge in the facing direction. Held objects ride along.
  (:action drive-forward
    :parameters (?a ?b - loc ?h - heading)
    :precondition (and (robot-at ?a) (facing ?h) (edge ?a ?b ?h) (not (edge-closed ?a ?b)))
    :effect (and (not (robot-at ?a)) (robot-at ?b)
                 (forall (?o - obj)
                   (when (holding ?o)
                     (and (not (obj-at ?o ?a)) (obj-at ?o ?b))))))

  ;; Drive along the edge opposite to the facing direction; heading is unchanged.
  (:action drive-backward
    :parameters (?a ?b - loc ?h - heading ?g - heading)
    :precondition (and (robot-at ?a) (facing ?h) (opposite ?h ?g) (edge ?a ?b ?g) (not (edge-closed ?a ?b)))
    :effect (and (not (robot-at ?a)) (robot-at ?b)
                 (forall (?o - obj)
                   (when (holding ?o)
                     (and (not (obj-at ?o ?a)) (obj-at ?o ?b))))))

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
    :effect (and (hand-open) (not (hand-closed)) (not (gentle-carry))
                 (forall (?o - obj) (when (holding ?o) (not (holding ?o))))))

  (:action grasp
    :parameters (?o - obj ?l - loc)
    :precondition (and (robot-at ?l) (obj-at ?o ?l) (hand-open) (arm-at extended-low))
    :effect (and (holding ?o) (hand-closed) (not (hand-open))))

  ;; Low-force, slow grasp/carry for fragile objects.
  (:action grasp-gentle
    :parameters (?o - obj ?l - loc)
    :precondition (and (robot-at ?l) (obj-at ?o ?l) (hand-open) (arm-at extended-low))
    :effect (and (holding ?o) (gentle-carry) (hand-closed) (not (hand-open))))

  ;; Push an object ahead of the robot (no grasp). Hand must be closed, arm low.
  (:action push
    :parameters (?o - obj ?a ?b - loc ?h - heading)
    :precondition (and (robot-at ?a) (obj-at ?o ?a) (facing ?h) (edge ?a ?b ?h)
                       (not (edge-closed ?a ?b))
                       (arm-at extended-low) (hand-closed) (not (holding ?o)))
    :effect (and (not (robot-at ?a)) (robot-at ?b)
                 (not (obj-at ?o ?a)) (obj-at ?o ?b)
                 (forall (?x - obj)
                   (when (holding ?x)
                     (and (not (obj-at ?x ?a)) (obj-at ?x ?b))))))

  ;; Low-force, slow push for fragile objects or low-friction ice surfaces.
  (:action push-gentle
    :parameters (?o - obj ?a ?b - loc ?h - heading)
    :precondition (and (robot-at ?a) (obj-at ?o ?a) (facing ?h) (edge ?a ?b ?h)
                       (not (edge-closed ?a ?b))
                       (arm-at extended-low) (hand-closed) (not (holding ?o)))
    :effect (and (not (robot-at ?a)) (robot-at ?b)
                 (not (obj-at ?o ?a)) (obj-at ?o ?b)
                 (forall (?x - obj)
                   (when (holding ?x)
                     (and (not (obj-at ?x ?a)) (obj-at ?x ?b))))))

  ;; Press the unlock button for a locked door (hand open, arm stowed; arm extends & retracts).
  (:action press-button
    :parameters (?d - door ?l - loc ?h - heading)
    :precondition (and (robot-at ?l) (facing ?h) (button-for ?d ?l ?h)
                       (door-locked ?d) (hand-open) (arm-at stowed))
    :effect (and (not (door-locked ?d))))

  ;; Push an unlocked closed door open from its approach waypoint.
  (:action open-door
    :parameters (?d - door ?l - loc ?h - heading)
    :precondition (and (robot-at ?l) (facing ?h) (door-approach ?d ?l ?h)
                       (not (door-locked ?d)) (door-closed ?d) (hand-open) (arm-at stowed))
    :effect (and (not (door-closed ?d))
                 (forall (?x ?y - loc)
                   (when (door-edge ?d ?x ?y)
                     (not (edge-closed ?x ?y))))))
)
