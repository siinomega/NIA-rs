use ndarray::Array1;

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
}

pub struct Sampler {
    config: SamplerConfig,
    rng_state: u64,
}

#[derive(Debug)]
pub enum SamplerError {
    InvalidTemperature,
    InvalidTopP,
    InvalidMinP,
    InvalidRepetitionPenalty,
    InvalidLogits,
    EmptyDistribution,
    NoValidToken,
}

type Candidate = (u32, f32);

impl SamplerConfig {
    pub fn default() -> Self {
        SamplerConfig {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.0,
            seed: None,
        }
    }
    pub fn set_values(
        temp: f32,
        k: usize,
        p: f32,
        p_min: f32,
        repeat_penalty: f32,
        seed: Option<u64>,
    ) -> Self {
        Self {
            temperature: temp,
            top_k: k,
            top_p: p,
            min_p: p_min,
            repetition_penalty: repeat_penalty,
            seed,
        }
    }
}

impl SamplerConfig {
    pub fn validate(&self) -> Result<(), SamplerError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplerError::InvalidTemperature);
        }
        if !(0.0..=1.0).contains(&self.top_p) {
            return Err(SamplerError::InvalidTopP);
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(SamplerError::InvalidMinP);
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(SamplerError::InvalidRepetitionPenalty);
        }
        Ok(())
    }
}

impl Sampler {
    pub fn load(config: SamplerConfig) -> Result<Self, SamplerError> {
        config.validate()?;
        let rng_state = config.seed.unwrap_or_else(Self::random_seed);
        Ok(Self { config, rng_state })
    }

    pub fn validate_logits(&self, logits: &Array1<f32>) -> Result<(), SamplerError> {
        if logits.is_empty() {
            return Err(SamplerError::InvalidLogits);
        }
        if logits.iter().any(|x| x.is_nan() || *x == f32::INFINITY) {
            return Err(SamplerError::InvalidLogits);
        }
        if !logits.iter().any(|x| x.is_finite()) {
            return Err(SamplerError::EmptyDistribution);
        }
        Ok(())
    }
    pub fn sampler(
        &mut self,
        logits: &Array1<f32>,
        previous_tokens: &[u32],
    ) -> Result<u32, SamplerError> {
        self.validate_logits(logits)?;

        let mut candidates: Vec<Candidate> = logits
            .iter()
            .enumerate()
            .map(|(i, &logit)| (i as u32, logit))
            .collect();

        self.apply_repetition_penalty(&mut candidates, previous_tokens);

        candidates.retain(|c| c.1.is_finite());
        if candidates.is_empty() {
            return Err(SamplerError::EmptyDistribution);
        }

        if self.config.temperature == 0.0 {
            return Ok(Self::argmax(&candidates));
        }

        self.apply_top_k(&mut candidates);
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        self.apply_top_p(&mut candidates);
        self.apply_min_p(&mut candidates);

        self.draw(&candidates)
    }
}

impl Sampler {
    fn apply_repetition_penalty(&self, candidates: &mut [Candidate], previous_tokens: &[u32]) {
        let penalty = self.config.repetition_penalty;
        if penalty == 1.0 {
            return;
        }
        let mut seen = previous_tokens.to_vec();
        seen.sort_unstable();
        seen.dedup();
        for id in seen {
            if let Some(c) = candidates.get_mut(id as usize) {
                c.1 = if c.1 > 0.0 {
                    c.1 / penalty
                } else {
                    c.1 * penalty
                };
            }
        }
    }

    fn argmax(candidates: &[Candidate]) -> u32 {
        let mut best = candidates[0];
        for &c in &candidates[1..] {
            if c.1 > best.1 {
                best = c;
            }
        }
        best.0
    }

    fn apply_top_k(&self, candidates: &mut Vec<Candidate>) {
        let k = self.config.top_k;
        if k > 0 && k < candidates.len() {
            candidates.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            candidates.truncate(k);
        }
    }
    
    fn apply_top_p(&self, candidates: &mut Vec<Candidate>) {
        if self.config.top_p >= 1.0 {
            return;
        }
        let probs = Self::softmax(candidates, 1.0);
        let mut cumulative = 0.0;
        let mut keep = candidates.len();
        for (i, p) in probs.iter().enumerate() {
            cumulative += p;
            if cumulative >= self.config.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        candidates.truncate(keep);
    }


    fn apply_min_p(&self, candidates: &mut Vec<Candidate>) {
        if self.config.min_p <= 0.0 {
            return;
        }
        let threshold = candidates[0].1 as f64 + (self.config.min_p as f64).ln();
        let keep = candidates
            .iter()
            .take_while(|c| c.1 as f64 >= threshold)
            .count();
        candidates.truncate(keep.max(1));
    }

    fn softmax(candidates: &[Candidate], temperature: f32) -> Vec<f64> {
        let max = candidates[0].1 as f64;
        let weights: Vec<f64> = candidates
            .iter()
            .map(|c| ((c.1 as f64 - max) / temperature as f64).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        weights.into_iter().map(|w| w / total).collect()
    }
    
    fn draw(&mut self, candidates: &[Candidate]) -> Result<u32, SamplerError> {
        let probs = Self::softmax(candidates, self.config.temperature);
        let r = self.next_f64();
        let mut cumulative = 0.0;
        for (c, p) in candidates.iter().zip(&probs) {
            cumulative += p;
            if r < cumulative {
                return Ok(c.0);
            }
        }

        candidates
            .last()
            .map(|c| c.0)
            .ok_or(SamplerError::NoValidToken)
    }
}

impl Sampler {
    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }


    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn random_seed() -> u64 {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        use std::time::{SystemTime, UNIX_EPOCH};

        let clock = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        clock ^ RandomState::new().build_hasher().finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use std::collections::HashSet;

    fn make(tweak: impl FnOnce(&mut SamplerConfig)) -> Sampler {
        let mut config = SamplerConfig {
            seed: Some(42),
            ..SamplerConfig::default()
        };
        tweak(&mut config);
        Sampler::load(config).unwrap()
    }

    fn no_filters(c: &mut SamplerConfig) {
        c.temperature = 1.0;
        c.top_k = 0;
        c.top_p = 1.0;
        c.min_p = 0.0;
    }

    fn logits_from_probs(probs: &[f32]) -> Array1<f32> {
        probs.iter().map(|p| p.ln()).collect()
    }

    fn tokens_seen(s: &mut Sampler, logits: &Array1<f32>, draws: usize) -> HashSet<u32> {
        (0..draws)
            .map(|_| s.sampler(logits, &[]).unwrap())
            .collect()
    }

    #[test]
    fn greedy_picks_argmax_and_lowest_id_on_ties() {
        let mut s = make(|c| c.temperature = 0.0);
        assert_eq!(s.sampler(&array![0.1_f32, 2.0, 1.0], &[]).unwrap(), 1);
        assert_eq!(s.sampler(&array![1.0_f32, 3.0, 3.0], &[]).unwrap(), 1);
    }

    #[test]
    fn top_k_one_is_argmax() {
        let mut s = make(|c| {
            c.temperature = 1.0;
            c.top_k = 1;
        });
        let logits = array![0.5_f32, 0.2, 0.9, 0.1];
        assert_eq!(tokens_seen(&mut s, &logits, 50), HashSet::from([2]));
    }

    #[test]
    fn same_seed_same_sequence() {
        let logits = Array1::<f32>::zeros(50);
        let run = |seed: u64| {
            let mut s = make(|c| {
                no_filters(c);
                c.seed = Some(seed);
            });
            (0..100)
                .map(|_| s.sampler(&logits, &[]).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(run(7), run(7));
        assert_ne!(run(7), run(8));
    }

    #[test]
    fn masked_tokens_are_never_sampled() {
        let mut s = make(no_filters);
        let logits = array![f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY, 0.0];
        assert_eq!(tokens_seen(&mut s, &logits, 500), HashSet::from([1, 3]));
    }

    #[test]
    fn repetition_penalty_divides_positive_and_multiplies_negative_logits() {
        let mut s = make(|c| {
            c.temperature = 0.0;
            c.repetition_penalty = 1.5;
        });
        assert_eq!(s.sampler(&array![2.0_f32, 1.9], &[0]).unwrap(), 1);
        assert_eq!(s.sampler(&array![-1.0_f32, -1.1], &[0]).unwrap(), 1);
    }

    #[test]
    fn repetition_penalty_counts_each_token_once_and_ignores_unknown_ids() {
        let mut s = make(|c| {
            c.temperature = 0.0;
            c.repetition_penalty = 1.2;
        });
        assert_eq!(s.sampler(&array![3.0_f32, 2.2], &[0, 0]).unwrap(), 0);
        assert_eq!(s.sampler(&array![3.0_f32, 2.2], &[999]).unwrap(), 0);
    }

    #[test]
    fn top_p_cuts_the_tail() {
        let logits = logits_from_probs(&[0.5, 0.3, 0.1, 0.1]);
        let mut s = make(|c| {
            no_filters(c);
            c.top_p = 0.7;
        });
        assert_eq!(tokens_seen(&mut s, &logits, 300), HashSet::from([0, 1]));
    }

    #[test]
    fn min_p_drops_unlikely_tokens() {
        let logits = logits_from_probs(&[0.6, 0.3, 0.06, 0.04]);
        let mut s = make(|c| {
            no_filters(c);
            c.min_p = 0.2;
        });
        assert_eq!(tokens_seen(&mut s, &logits, 300), HashSet::from([0, 1]));
    }

    #[test]
    fn sampling_follows_the_softmax() {
        let probs = [0.7_f32, 0.2, 0.1];
        let logits = logits_from_probs(&probs);
        let mut s = make(no_filters);
        let n = 20_000;
        let mut counts = [0usize; 3];
        for _ in 0..n {
            counts[s.sampler(&logits, &[]).unwrap() as usize] += 1;
        }
        for (count, p) in counts.iter().zip(probs) {
            let freq = *count as f32 / n as f32;
            assert!((freq - p).abs() < 0.02, "freq {freq} vs p {p}");
        }
    }

    #[test]
    fn low_temperature_sharpens_the_distribution() {
        let logits = logits_from_probs(&[0.6, 0.4]);
        let mut s = make(|c| {
            no_filters(c);
            c.temperature = 0.1;
        });
        let best = (0..1000)
            .filter(|_| s.sampler(&logits, &[]).unwrap() == 0)
            .count();
        assert!(best > 950, "best = {best}");
    }

    #[test]
    fn validate_logits_rules() {
        let s = make(|_| {});
        let check = |a: Array1<f32>| s.validate_logits(&a);
        assert!(check(array![1.0_f32, -2.0, 0.0]).is_ok());
        assert!(check(array![1.0_f32, f32::NEG_INFINITY]).is_ok());
        assert!(matches!(
            check(Array1::<f32>::zeros(0)),
            Err(SamplerError::InvalidLogits)
        ));
        assert!(matches!(
            check(array![1.0_f32, f32::NAN]),
            Err(SamplerError::InvalidLogits)
        ));
        assert!(matches!(
            check(array![1.0_f32, f32::INFINITY]),
            Err(SamplerError::InvalidLogits)
        ));
        assert!(matches!(
            check(array![f32::NEG_INFINITY, f32::NEG_INFINITY]),
            Err(SamplerError::EmptyDistribution)
        ));
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let err = |tweak: fn(&mut SamplerConfig)| {
            let mut c = SamplerConfig::default();
            tweak(&mut c);
            Sampler::load(c).err()
        };
        assert!(matches!(
            err(|c| c.temperature = -1.0),
            Some(SamplerError::InvalidTemperature)
        ));
        assert!(matches!(
            err(|c| c.top_p = 1.5),
            Some(SamplerError::InvalidTopP)
        ));
        assert!(matches!(
            err(|c| c.min_p = -0.1),
            Some(SamplerError::InvalidMinP)
        ));
        assert!(matches!(
            err(|c| c.repetition_penalty = 0.0),
            Some(SamplerError::InvalidRepetitionPenalty)
        ));
        assert!(err(|_| {}).is_none());
    }
}