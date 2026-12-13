package llamacpp

import "testing"

func TestLoadReason(t *testing.T) {
	// Lines as llama-server logged them for Ollama's qwen3-coder-next.
	log := []string{
		"0.00.318.348 W load: control-looking token: 151660 '<|fim_middle|>' was not control-type; this is probably a bug in the model. its type will be overridden",
		"0.00.390.641 E llama_model_load: error loading model: check_tensor_dims: tensor 'blk.0.ssm_dt.bias' not found",
		"0.00.390.646 E llama_model_load_from_file_impl: failed to load model",
		"0.00.390.660 E srv    load_model: failed to load model, '/x/blob'",
	}
	var errs []string
	for _, l := range log {
		if isErrorLine(l) {
			errs = append(errs, cleanLogLine(l))
		}
	}
	if len(errs) != 3 {
		t.Fatalf("error lines: %q", errs)
	}
	if got, want := loadReason(errs), "check_tensor_dims: tensor 'blk.0.ssm_dt.bias' not found"; got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	if got := loadReason(nil); got == "" {
		t.Error("no reason for an empty log")
	}
}
