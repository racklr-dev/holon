(ns holon.agent.env
  "Environment protocol for the agent loop. An environment is reset to an
  initial observation and stepped with the agent's action vector, returning
  {:observation obs :reward number :done? bool :info map}.")

(defprotocol Env
  (reset-env [env]
    "Reset the environment and return the initial observation map.")
  (step-env [env action]
    "Take `action` (the policy's action vector) and return
    {:observation obs :reward r :done? bool :info map}."))
