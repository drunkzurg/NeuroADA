OUTLINE = r"""
============================================================
DECODER-GUIDED bGPFA TRAINING OUTLINE (PSEUDOCODE)
============================================================

Purpose
-------
Use a decoder-derived feedback signal to pick *training length* (and later,
hyperparameters) for bGPFA.

Main feedback metric
--------------------
We decode press vs no-press from inferred latents using a window-search
decoder (variable start AND variable window size) plus a shuffle baseline:

  deltaA = A - A_shuf

where A is decoder accuracy and A_shuf is accuracy after label shuffling.

Training stops when decoder performance plateaus or declines (with patience).

Definitions we care about
-------------------------
epoch:
  One full pass through the training dataset.

dataset_passes:
  A *continuous* pass counter, useful for minibatch training.
  If there are n_batches per epoch, then each batch adds 1/n_batches.


============================================================
0) SETTINGS (to standardize across rats)
============================================================

GLOBAL_BGPFA_HPARAMS:
  d_fit, ell0_bins, rho, ard, learn_sigma
  lr, n_mc, batch_size, max_epochs

DECODER_PARAMS:
  min_window_bins, max_window_bins
  start_step_bins, len_step_bins
  n_splits, n_shuffles, reg, seed
  score_mode: "peak" or "mean_task"

EVAL_AND_STOPPING:
  eval_every_epochs
  min_improve
  patience_evals
  decline_patience
  smooth_k  (optional rolling mean)
  max_wall_epochs


============================================================
1) (FUTURE) HYPERPARAMETER SEARCH WRAPPER
============================================================

For now, decoder guides *training length*. Later:

  for candidate_hparams in hyperparam_candidates:
      result = decoder_guided_train(candidate_hparams)
  pick best candidate by best decoder score (and/or compute efficiency)


============================================================
2) DECODER-GUIDED TRAINING PER RAT
============================================================

for rat in all_rats:

  ----------------------------------------------------------
  2.1 Load data
  ----------------------------------------------------------
  Y_train, y_train = load_neural_and_labels(rat)
  Y_val, y_val     = make_validation_split(Y_train, y_train)

  NOTE: Prefer scoring the decoder on held-out trials.
        Options:
          (A) infer latents on all trials, score decoder only on val trials
          (B) infer latents separately for train/val, score on val

  ----------------------------------------------------------
  2.2 Initialize model + optimizer
  ----------------------------------------------------------
  model     = init_bgpfa(Y_train, **GLOBAL_BGPFA_HPARAMS)
  optimizer = Adam(model.parameters(), lr=..., betas=(0.9, 0.999))

  ----------------------------------------------------------
  2.3 Tracking structures
  ----------------------------------------------------------
  epoch          = 0
  dataset_passes = 0.0

  hist:
    - epoch[]
    - dataset_passes[]
    - val_elbo[]
    - dec_score[]                 # scalar: peak deltaA_win (or mean_task)
    - best_window[]               # (t0, t1, t_center)
    - deltaA_win_curve[]          # (win_tc, deltaA_win)
    - deltaA_fixed_curve[]        # (t_sec, deltaA_fixed(t))

  best checkpoint (decoder objective is primary):
    - best_dec_score
    - best_state_dict
    - best_epoch / best_dataset_passes
    - best_window
    - best_decoder_plane (w,b,dims)  # fit on chosen window using window-mean features
    - best_deltaA_win_curve
    - best_deltaA_fixed_curve

  early stop counters:
    - no_improve_evals
    - decline_streak
    - prev_score

  ----------------------------------------------------------
  2.4 Training loop
  ----------------------------------------------------------
  n_batches = num_batches(Y_train, batch_size)
  pass_per_batch = 1 / n_batches

  while True:
    epoch += 1

    # Train one epoch
    for batch in iterate_batches(Y_train, batch_size):
      elbo = model.compute_elbo(batch, n_mc=...)
      loss = -elbo
      optimizer.step(loss)
      dataset_passes += pass_per_batch

    # Optional: validation ELBO
    val_elbo = model.compute_elbo(Y_val)

    # Periodic decoder evaluation
    if epoch % eval_every_epochs == 0:

      # Infer latents
      lat_mu = model.infer_latents(Y_train)  # (n_trials, T, d_fit)

        # Window decode SEARCH (both edges move)
      # Each window uses features:
      #   Xw = mean_t(lat_mu[:, t0:t1, dims])  -> one 3D point per trial
        (win_t0, win_t1, win_tc, win_len_bins, A_win, A_shuf_win, deltaA_win) = window_decode_search_variable(
          lat_mu, y_train,
          min_window_bins, max_window_bins,
          start_step_bins, len_step_bins,
          n_splits, n_shuffles,
          reg, seed
      )

      # Choose scalar score for early stopping
      if score_mode == "peak":
        dec_score = max(deltaA_win)
      else:
        dec_score = mean(deltaA_win within predefined task window)

      best_window_idx = argmax(deltaA_win)
      chosen_window = (win_t0[best_window_idx], win_t1[best_window_idx], win_tc[best_window_idx])

      # Fit a plane on the chosen window (visualization-friendly midplane)
      dims = choose_3_latent_dims(model)  # ARD top-3 by default
      Xw_best = window_mean_features(lat_mu, dims, chosen_window)
      (w, b) = fit_lda_plane(Xw_best, y_train, prior="equal", reg=reg)

      # Score that FIXED plane across all time bins
      (A_fixed_t, A_shuf_fixed_t, deltaA_fixed_t) = score_fixed_plane_over_time(lat_mu, y_train, dims, w, b)

      # Log histories
      append(hist, epoch, dataset_passes, val_elbo, dec_score, chosen_window,
             deltaA_win_curve=(win_tc, deltaA_win),
             deltaA_fixed_curve=(t_sec, deltaA_fixed_t))

      # Checkpoint if decoder score improves
      if dec_score > best_dec_score + min_improve:
        save best_state_dict
        reset no_improve_evals and decline_streak
      else:
        no_improve_evals += 1
        decline_streak = decline_streak + 1 if dec_score < prev_score else 0

      # STOPPING RULES (decoder-driven)
      if no_improve_evals >= patience_evals:
        break
      if decline_streak >= decline_patience:
        break

    if epoch >= max_wall_epochs:
      break

  ----------------------------------------------------------
  2.5 Restore best checkpoint and export
  ----------------------------------------------------------
  model.load_state_dict(best_state_dict)
  lat_mu_best = model.infer_latents(Y_train)

  save model, latents, and history


============================================================
3) REQUIRED PLOTS / OUTPUTS
============================================================

(A) Window decoder curve at BEST checkpoint
  - x: window center time (win_tc)
  - y: deltaA_win
  - highlight chosen window (t0..t1) on top

(B) Training progress: decoder score vs dataset_passes
  - x: dataset_passes (continuous)
  - y: dec_score (peak deltaA_win)
  - optionally overlay val_elbo on a secondary axis
  - optionally mark integer epoch boundaries

(C) Fixed-plane deltaA(t) over ALL time bins (best checkpoint)
  - plane was chosen on a window, but we score it across all t
  - shade/mark the chosen window region

"""
