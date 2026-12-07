package main

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
)

const maxPagedOutBytes int64 = 8 << 30

type Layer struct {
	MediaType string `json:"mediaType"`
	Size      int64  `json:"size"`
}

type Manifest struct {
	Layers []Layer `json:"layers"`
}

func (m *Manifest) TensorLayers() []Layer {
	layers := slices.Clone(m.Layers)
	return slices.DeleteFunc(layers, func(layer Layer) bool {
		return layer.MediaType != "application/vnd.ollama.image.tensor"
	})
}

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: ollama-metadata-input manifest.json config.json")
		os.Exit(2)
	}
	manifestData, err := os.ReadFile(os.Args[1])
	if err != nil {
		panic(err)
	}
	var manifest Manifest
	if err := json.Unmarshal(manifestData, &manifest); err != nil {
		panic(err)
	}
	configData, err := os.ReadFile(os.Args[2])
	if err != nil {
		panic(err)
	}
	encoder := json.NewEncoder(os.Stdout)
	for _, context := range []int{16384, 49152, 65536, 128000} {
		estimate, err := predictMemory(&manifest, configData, context)
		if err != nil {
			panic(err)
		}
		row := struct {
			MemoryEstimate
			Total uint64
		}{estimate, estimate.Total()}
		if err := encoder.Encode(row); err != nil {
			panic(err)
		}
	}
}
