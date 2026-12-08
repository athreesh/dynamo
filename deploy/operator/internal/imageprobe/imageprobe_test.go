/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package imageprobe

import (
	"context"
	"encoding/base64"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestParse(t *testing.T) {
	for image, want := range map[string]Reference{
		"busybox":             {"registry-1.docker.io", "library/busybox", "latest"},
		"docker.io/foo/bar:1": {"registry-1.docker.io", "foo/bar", "1"},
		"nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly:20261130-9f1f082": {"nvcr.io", "nvidia/ai-dynamo/vllm-runtime-nightly", "20261130-9f1f082"},
		"localhost:5000/x@sha256:abc":                                    {"localhost:5000", "x", "sha256:abc"},
		"ghcr.io/a/b":                                                    {"ghcr.io", "a/b", "latest"},
	} {
		got, err := Parse(image)
		if err != nil || got != want {
			t.Errorf("Parse(%q) = %+v, %v; want %+v", image, got, err, want)
		}
	}
	if _, err := Parse("bad image"); err == nil {
		t.Error("a reference with a space must not parse")
	}
}

func TestRegistryHost(t *testing.T) {
	for entry, want := range map[string]string{
		"nvcr.io": "nvcr.io", "docker.io": "registry-1.docker.io", "localhost:5000": "localhost:5000",
		"10.0.0.1:443": "10.0.0.1:443", "": "", " ": "", "myregistry": "", "https://nvcr.io": "",
		"nvcr.io/nvidia": "", "u@nvcr.io": "", " nvcr.io": "",
	} {
		got, err := RegistryHost(entry)
		if got != want || (want == "") != (err != nil) {
			t.Errorf("RegistryHost(%q) = %q, %v; want %q", entry, got, err, want)
		}
	}
}

func TestCredentialsFor(t *testing.T) {
	auth := base64.StdEncoding.EncodeToString([]byte("u:p"))
	configs := [][]byte{[]byte(`{"auths":{"https://nvcr.io":{"auth":"` + auth + `"},"ghcr.io":{"username":"g","password":"h"}}}`)}
	configs = append(configs, []byte(`{"auths":{"nvcr.io":{"username":"v","password":"w"}}}`))
	if creds, err := CredentialsFor("nvcr.io", configs); err != nil || len(creds) != 2 || creds[0] != (Credential{"u", "p"}) || creds[1].Username != "v" {
		t.Fatalf("nvcr.io: %+v, %v", creds, err)
	}
	if creds, _ := CredentialsFor("ghcr.io", configs); len(creds) != 1 || creds[0].Username != "g" {
		t.Fatalf("ghcr.io: %+v", creds)
	}
	if creds, _ := CredentialsFor("quay.io", configs); len(creds) != 0 {
		t.Fatalf("quay.io must have no credential, got %+v", creds)
	}
	if _, err := CredentialsFor("nvcr.io", [][]byte{[]byte("not json")}); err == nil {
		t.Fatal("a malformed pull secret must be an error")
	}
}

// registry serves one repository behind a bearer-token challenge; the token service accepts
// anonymous pulls only when public is true, else only user u / password p.
func registry(t *testing.T, public bool) *httptest.Server {
	var server *httptest.Server
	server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/token":
			user, pass, ok := r.BasicAuth()
			if !public && (!ok || user != "u" || pass != "p") {
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			if r.URL.Query().Get("scope") != "repository:team/app:pull" {
				t.Errorf("token scope = %q", r.URL.Query().Get("scope"))
			}
			_, _ = w.Write([]byte(`{"token":"t0k"}`))
		case strings.HasPrefix(r.URL.Path, "/v2/team/app/manifests/"):
			if r.Header.Get("Authorization") != "Bearer t0k" {
				w.Header().Set("WWW-Authenticate", `Bearer realm="`+server.URL+`/token",service="test",scope="repository:team/app:pull"`)
				w.WriteHeader(http.StatusUnauthorized)
				return
			}
			if !strings.Contains(r.Header.Get("Accept"), "application/vnd.oci.image.index.v1+json") {
				t.Errorf("Accept = %q", r.Header.Get("Accept"))
			}
			if strings.HasSuffix(r.URL.Path, "/v1") {
				w.WriteHeader(http.StatusOK)
				return
			}
			w.WriteHeader(http.StatusNotFound)
		case r.URL.Path == "/v2/broken/manifests/v1":
			w.WriteHeader(http.StatusBadGateway)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	return server
}

func TestProbe(t *testing.T) {
	ctx := context.Background()
	private := registry(t, false)
	defer private.Close()
	host := strings.TrimPrefix(private.URL, "http://")
	ref := func(repo, tag string) Reference { return Reference{Registry: host, Repository: repo, Reference: tag} }
	cases := []struct {
		name            string
		ref             Reference
		cred            *Credential
		found, definite bool
	}{
		{"found with credential", ref("team/app", "v1"), &Credential{"u", "p"}, true, true},
		{"missing tag", ref("team/app", "v2"), &Credential{"u", "p"}, false, true},
		{"anonymous refusal is indefinite", ref("team/app", "v1"), nil, false, false},
		{"wrong credential", ref("team/app", "v1"), &Credential{"u", "x"}, false, true},
		{"registry error is indefinite", ref("broken", "v1"), nil, false, false},
	}
	for _, c := range cases {
		got := Probe(ctx, private.Client(), "http", c.ref, c.cred)
		if got.Found != c.found || got.Definite != c.definite {
			t.Errorf("%s: %+v", c.name, got)
		}
	}
	twoCreds := []Credential{{"u", "x"}, {"u", "p"}}
	if got := ProbeWith(ctx, private.Client(), "http", ref("team/app", "v1"), twoCreds); !got.Found {
		t.Errorf("the second pull secret must be tried: %+v", got)
	}
	if got := ProbeWith(ctx, private.Client(), "http", ref("team/app", "v1"), twoCreds[:1]); got.Found || !got.Definite {
		t.Errorf("a refused pull secret is definite: %+v", got)
	}
	public := registry(t, true)
	defer public.Close()
	publicRef := Reference{Registry: strings.TrimPrefix(public.URL, "http://"), Repository: "team/app", Reference: "v1"}
	if got := Probe(ctx, public.Client(), "http", publicRef, nil); !got.Found || !got.Definite {
		t.Errorf("anonymous pull of a public image: %+v", got)
	}
	unreachable := Reference{Registry: "127.0.0.1:1", Repository: "a", Reference: "b"}
	if got := Probe(ctx, http.DefaultClient, "http", unreachable, nil); got.Definite {
		t.Errorf("an unreachable registry must be indefinite: %+v", got)
	}
}

func TestTrustedRealm(t *testing.T) {
	hub := Reference{Registry: "registry-1.docker.io", Repository: "library/x", Reference: "1"}
	ghcr := Reference{Registry: "ghcr.io", Repository: "a/b", Reference: "1"}
	for _, c := range []struct {
		realm string
		ref   Reference
		want  bool
	}{
		{"https://ghcr.io/token", ghcr, true},
		{"https://auth.docker.io/token", hub, true},
		{"http://ghcr.io/token", ghcr, false},
		{"https://evil.example/token", ghcr, false},
		{"https://auth.docker.io/token", ghcr, false},
		{"https://u:p@ghcr.io/token", ghcr, false},
	} {
		if got := trustedRealm(c.realm, "https", c.ref); got != c.want {
			t.Errorf("trustedRealm(%q, %s) = %v", c.realm, c.ref.Registry, got)
		}
	}
}

// A registry that names a foreign token service, or redirects, must not cause any request
// to reach the other host.
func TestProbeSendsNothingToUntrustedHosts(t *testing.T) {
	var foreignHits int
	foreign := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		foreignHits++
		_, _ = w.Write([]byte(`{"token":"t0k"}`))
	}))
	defer foreign.Close()
	hostile := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/redirect") {
			http.Redirect(w, r, foreign.URL+"/v2/x/manifests/v1", http.StatusTemporaryRedirect)
			return
		}
		w.Header().Set("WWW-Authenticate", `Bearer realm="`+foreign.URL+`/token",service="x"`)
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer hostile.Close()
	host := strings.TrimPrefix(hostile.URL, "http://")
	cred := &Credential{"u", "p"}
	for _, tag := range []string{"v1", "redirect"} {
		got := Probe(context.Background(), hostile.Client(), "http", Reference{Registry: host, Repository: "x", Reference: tag}, cred)
		if got.Found || got.Definite {
			t.Errorf("%s: %+v; want indefinite", tag, got)
		}
	}
	if foreignHits != 0 {
		t.Fatalf("the foreign host received %d requests", foreignHits)
	}
}

func TestRegistryHostErrorOmitsValue(t *testing.T) {
	if _, err := RegistryHost("https://user:s3cret@nvcr.io"); err == nil || strings.Contains(err.Error(), "s3cret") {
		t.Fatalf("error %v must not echo the entry", err)
	}
}
