(ns holon.encoders
  "SDR encoders in the HTM style (Cui, Ahmad & Hawkins 2016; NuPIC scalar
  encoder): values become sparse binary codes whose overlap reflects
  similarity.

  - `scalar-encoder`: a value in [min, max] is mapped to one of `buckets`
    positions; a window of `w` contiguous active bits slides one bit per
    bucket, so adjacent values share w-1 bits and far values share none.
  - `date-time-encoder`: day-of-week code (union with a `w`-bit block) +
    time-of-day scalar code + weekend flag.
  - SDRs are sorted long-arrays of active bit indices, as in holon.sdr."
  (:require [holon.rng :as rng]
            [holon.sdr :as sdr]))

(set! *unchecked-math* true)

(defn- contiguous ^longs [start w]
  (let [a (long-array w)]
    (dotimes [i w] (aset a i (+ (long start) i)))
    a))

(defn scalar-encoder
  "Build a scalar encoder: {:min :max :w :buckets :n :encode f :decode f}.
  `encode` takes a number and returns an SDR of w contiguous bits starting at
  the bucket index; `decode` takes an SDR and returns [lo hi], the range of
  values whose windows cover or touch its bits."
  [{:keys [w buckets] :as opts :or {w 21 buckets 22}}]
  (when (< (long buckets) 1) (throw (ex-info "buckets must be >= 1" {:buckets buckets})))
  (when (< (long w) 1) (throw (ex-info "w must be >= 1" {:w w})))
  (let [lo (double (or (:min opts) 0.0))
        hi (double (or (:max opts) 1.0))
        w (long w)
        buckets (long buckets)
        n (+ w (dec buckets))
        clamp (fn [v] (let [v (double v)] (if (< v lo) lo (if (> v hi) hi v))))
        bucket-of (fn [v]
                    (let [v (clamp v)]
                      (if (= lo hi)
                        0
                        (long (Math/round (* (double (dec buckets))
                                             (/ (- v lo) (- hi lo))))))))
        val-of-bucket (fn [i]
                        (if (or (= lo hi) (= buckets 1))
                          lo
                          (+ lo (* (double i) (/ (- hi lo) (double (dec buckets)))))))
        encode (fn [v]
                 (contiguous (bucket-of v) w))
        decode (fn [^longs s]
                 (if (zero? (alength s))
                   [lo hi]
                   (let [lo-bit (aget s 0)
                         hi-bit (aget s (dec (alength s)))
                         lo-b (min (dec buckets) (max 0 (long lo-bit)))
                         hi-b (min (dec buckets) (max lo-b (- (long hi-bit) (dec w))))
                         step (if (or (= lo hi) (= buckets 1)) 0.0 (/ (- hi lo) (double (dec buckets))))
                         vlo (max lo (- (val-of-bucket lo-b) (* 0.5 step)))
                         vhi (min hi (+ (val-of-bucket hi-b) (* 0.5 step)))]
                     [vlo vhi])))]
    {:min lo :max hi :w w :buckets buckets :n n
     :encode encode :decode decode}))

(defn date-time-encoder
  "Encode [day-of-week minute-of-day] (day 0=Monday .. 6=Sunday, minute 0..1439).
  The code is the union of a disjoint 40-bit weekday block, a scalar code
  for minute-of-day (0..1439, shifted to time-offset), and a weekend flag
  block (weekend-bits contiguous bits when day >= 5).
  Returns {:n :encode f :weekday-codes ... :time-encoder ...}."
  [{:keys [time-w time-buckets weekend-bits]
    :or {time-w 21 time-buckets 96 weekend-bits 16}}]
  (let [weekday-w 40
        weekday-n (* 7 weekday-w)
        time-enc (scalar-encoder {:min 0.0 :max 1439.0 :w time-w :buckets time-buckets})
        time-offset weekday-n
        weekend-offset (+ weekday-n (long (:n time-enc)))
        n (+ weekend-offset (long weekend-bits))
        weekday-codes (mapv (fn [dow] (contiguous (* dow weekday-w) weekday-w)) (range 7))
        weekend-true (contiguous weekend-offset weekend-bits)
        encode-time (fn [minutes]
                      (let [t ^longs ((:encode time-enc) minutes)
                            shifted (long-array (alength t))]
                        (dotimes [i (alength t)]
                          (aset shifted i (+ time-offset (aget t i))))
                        shifted))
        encode (fn [[dow minutes]]
                 (let [dow (mod (long dow) 7)
                       a (sdr/union-sdr (nth weekday-codes dow) (encode-time minutes))]
                   (if (>= dow 5)
                     (sdr/union-sdr a weekend-true)
                     a)))]
    {:n n :encode encode :weekday-codes weekday-codes :time-encoder time-enc}))
