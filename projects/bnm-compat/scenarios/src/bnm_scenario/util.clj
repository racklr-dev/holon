(ns bnm-scenario.util
  "Pure deterministic helpers shared by the oracle and compat scenario
  drivers: calendar arithmetic matching bnm.time and a small LCG."
  (:require [clojure.string :as str]))

(defn days-from-civil
  ^long [^long y ^long m ^long d]
  (let [y (if (<= m 2) (dec y) y)
        era (quot (if (>= y 0) y (- y 399)) 400)
        yoe (- y (* era 400))
        doy (+ (quot (+ (* 153 (+ m (if (> m 2) -3 9))) 2) 5) (dec d))
        doe (+ (* yoe 365) (quot yoe 4) (- (quot yoe 100)) doy)]
    (+ (* era 146097) doe -719468)))

(defn civil-from-days
  [^long z]
  (let [z (+ z 719468)
        era (quot (if (>= z 0) z (- z 146096)) 146097)
        doe (- z (* era 146097))
        yoe (quot (- doe (quot doe 1460) (- (quot doe 36524)) (quot doe 146096)) 365)
        y (+ yoe (* era 400))
        doy (- doe (- (+ (* 365 yoe) (quot yoe 4)) (quot yoe 100)))
        mp (quot (+ (* 5 doy) 2) 153)
        d (inc (- doy (quot (+ (* 153 mp) 2) 5)))
        m (if (< mp 10) (+ mp 3) (- mp 9))]
    [(if (<= m 2) (inc y) y) m d]))

(defn date-str [^long z]
  (let [[y m d] (civil-from-days z)]
    (format "%04d%02d%02d" y m d)))

(defn day-of [^String s]
  (days-from-civil (Long/parseLong (subs s 0 4))
                   (Long/parseLong (subs s 4 6))
                   (Long/parseLong (subs s 6 8))))

(defn lcg-next
  "Deterministic 31-bit LCG: returns [new-state unit-double]."
  [^long state]
  (let [s (mod (+ (* 1103515245 state) 12345) 2147483648)
        u (/ (double (quot s 65536)) 32768.0)]
    [s u]))

(defn lcg-int
  "Deterministic integer in [0,n) using lcg."
  [^long state ^long n]
  (let [[s _] (lcg-next state)
        s2 (mod (+ (* 1103515245 s) 12345) 2147483648)]
    [s (quot s2 (quot 2147483648 (max 1 n)))]))

(defn range-vec [n] (vec (range n)))
