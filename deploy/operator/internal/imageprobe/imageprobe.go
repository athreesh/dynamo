/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Package imageprobe asks a container registry whether an image reference resolves, with the
// credentials a Pod would pull it with, without downloading it: one manifest HEAD (Docker
// Registry HTTP API v2), following a bearer-token challenge when the registry sends one.
package imageprobe

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
)

// Result is a probe outcome. Found is meaningful only when Definite is true; an indefinite
// result (network error, registry 5xx, an anonymous refusal, unexpected status) means the
// probe could not decide.
type Result struct {
	Found    bool
	Definite bool
	Detail   string
}

// Credential is a registry username and password (from a kubernetes.io/dockerconfigjson Secret).
type Credential struct{ Username, Password string }

// Reference is a parsed image reference.
type Reference struct {
	Registry   string // host[:port] to contact
	Repository string
	Reference  string // tag or digest
}

// manifestTypes are the media types a runtime accepts for a pullable image.
var manifestTypes = strings.Join([]string{
	"application/vnd.oci.image.index.v1+json",
	"application/vnd.oci.image.manifest.v1+json",
	"application/vnd.docker.distribution.manifest.list.v2+json",
	"application/vnd.docker.distribution.manifest.v2+json",
}, ", ")

// Parse splits an image reference the way container runtimes resolve it: a first path
// component with a dot or colon, or "localhost", is the registry; otherwise Docker Hub,
// where single-name repositories live under library/. No tag means "latest".
func Parse(image string) (Reference, error) {
	if image == "" || strings.ContainsAny(image, " \t") {
		return Reference{}, fmt.Errorf("invalid image reference %q", image)
	}
	name, ref := image, "latest"
	if at := strings.Index(name, "@"); at >= 0 {
		name, ref = name[:at], name[at+1:]
	} else if colon := strings.LastIndex(name, ":"); colon > strings.LastIndex(name, "/") {
		name, ref = name[:colon], name[colon+1:]
	}
	registry, repository := "registry-1.docker.io", name
	if slash := strings.Index(name, "/"); slash >= 0 {
		first := name[:slash]
		if strings.ContainsAny(first, ".:") || first == "localhost" {
			registry, repository = first, name[slash+1:]
		}
	}
	if registry == "docker.io" || registry == "index.docker.io" {
		registry = "registry-1.docker.io"
	}
	if registry == "registry-1.docker.io" && !strings.Contains(repository, "/") {
		repository = "library/" + repository
	}
	if repository == "" || ref == "" {
		return Reference{}, fmt.Errorf("invalid image reference %q", image)
	}
	return Reference{Registry: registry, Repository: repository, Reference: ref}, nil
}

// RegistryHost normalizes an explicit registry authority (host or host:port) such as an
// allowlist entry. Unlike Parse it applies no default: blank, unqualified ("myregistry"),
// schemed or path-bearing values are errors. The Docker Hub aliases map to registry-1.docker.io.
func RegistryHost(entry string) (string, error) {
	switch entry {
	case "docker.io", "index.docker.io", "registry-1.docker.io":
		return "registry-1.docker.io", nil
	}
	parsed, err := url.Parse("https://" + entry)
	if entry == "" || err != nil || parsed.Host != entry || parsed.Hostname() == "" ||
		!strings.Contains(parsed.Hostname(), ".") && parsed.Port() == "" && entry != "localhost" {
		// The value is left out: a pasted registry URL can carry credentials.
		return "", fmt.Errorf("not a registry host (want host or host:port, e.g. nvcr.io)")
	}
	return entry, nil
}

// CredentialsFor collects every credential for a registry host from dockerconfigjson
// documents, matching "host", "https://host" and Docker Hub's legacy key, in document order
// (a kubelet tries each pull secret in turn).
func CredentialsFor(registry string, configs [][]byte) ([]Credential, error) {
	var out []Credential
	keys := []string{registry, "https://" + registry}
	if registry == "registry-1.docker.io" {
		keys = append(keys, "docker.io", "index.docker.io", "https://index.docker.io/v1/")
	}
	for _, raw := range configs {
		var config struct {
			Auths map[string]struct {
				Username string `json:"username"`
				Password string `json:"password"`
				Auth     string `json:"auth"`
			} `json:"auths"`
		}
		if err := json.Unmarshal(raw, &config); err != nil {
			return nil, fmt.Errorf("pull secret is not a dockerconfigjson document: %w", err)
		}
		for _, key := range keys {
			entry, ok := config.Auths[key]
			if !ok {
				continue
			}
			if entry.Username == "" && entry.Auth != "" {
				decoded, err := base64.StdEncoding.DecodeString(entry.Auth)
				if err != nil {
					return nil, fmt.Errorf("pull secret auth for %s is not base64: %w", key, err)
				}
				entry.Username, entry.Password, _ = strings.Cut(string(decoded), ":")
			}
			out = append(out, Credential{Username: entry.Username, Password: entry.Password})
			break
		}
	}
	return out, nil
}

// tokenHosts are registries whose bearer token service is on another host.
var tokenHosts = map[string]string{"registry-1.docker.io": "auth.docker.io"}

// trustedRealm reports whether credentials may go to a challenge's token service: the same
// scheme as the registry request ("https" outside tests) and the registry's own host or its
// known token host. The realm comes from the registry's response, so anything else could
// send a pull secret to a third party.
func trustedRealm(realm, scheme string, ref Reference) bool {
	parsed, err := url.Parse(realm)
	if err != nil || parsed.Scheme != scheme || parsed.User != nil {
		return false
	}
	return parsed.Host == ref.Registry || parsed.Host == tokenHosts[ref.Registry]
}

// Probe resolves one reference. scheme is "https" except in tests. Redirects are never
// followed, so no request (credentialed or not) leaves the registry or its token service.
func Probe(ctx context.Context, httpClient *http.Client, scheme string, ref Reference, cred *Credential) Result {
	noRedirect := *httpClient
	noRedirect.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	httpClient = &noRedirect
	manifestURL := fmt.Sprintf("%s://%s/v2/%s/manifests/%s", scheme, ref.Registry, ref.Repository, ref.Reference)
	response, err := head(ctx, httpClient, manifestURL, "", cred)
	if err != nil {
		return Result{Detail: err.Error()}
	}
	if response.StatusCode == http.StatusUnauthorized {
		challenge := response.Header.Get("WWW-Authenticate")
		if !strings.HasPrefix(strings.ToLower(challenge), "bearer ") {
			return verdict(response.StatusCode, cred)
		}
		token, err := fetchToken(ctx, httpClient, scheme, challenge, ref, cred)
		if err != nil {
			return Result{Detail: err.Error()}
		}
		if token == "" {
			return verdict(http.StatusUnauthorized, cred)
		}
		if response, err = head(ctx, httpClient, manifestURL, token, nil); err != nil {
			return Result{Detail: err.Error()}
		}
	}
	return verdict(response.StatusCode, cred)
}

// ProbeWith resolves a reference the way a kubelet pulls it: with each credential in turn until
// one finds the image, or anonymously when there is none. A definite failure from any
// credential outranks an indefinite one.
func ProbeWith(ctx context.Context, httpClient *http.Client, scheme string, ref Reference, creds []Credential) Result {
	if len(creds) == 0 {
		return Probe(ctx, httpClient, scheme, ref, nil)
	}
	var outcome Result
	for i := range creds {
		result := Probe(ctx, httpClient, scheme, ref, &creds[i])
		if result.Found {
			return result
		}
		if i == 0 || result.Definite && !outcome.Definite {
			outcome = result
		}
	}
	return outcome
}

func verdict(status int, cred *Credential) Result {
	who := "anonymously"
	if cred != nil {
		who = "with the pull secret"
	}
	switch {
	case status == http.StatusOK:
		return Result{Found: true, Definite: true}
	case status == http.StatusNotFound:
		return Result{Definite: true, Detail: "registry has no such manifest"}
	case status == http.StatusUnauthorized || status == http.StatusForbidden:
		// An anonymous refusal is not proof: node credential providers (ECR, GCR) can still pull.
		return Result{Definite: cred != nil, Detail: fmt.Sprintf("registry refused access %s (HTTP %d)", who, status)}
	}
	return Result{Detail: fmt.Sprintf("registry answered HTTP %d", status)}
}

func head(ctx context.Context, httpClient *http.Client, target, token string, cred *Credential) (*http.Response, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodHead, target, nil)
	if err != nil {
		return nil, err
	}
	request.Header.Set("Accept", manifestTypes)
	if token != "" {
		request.Header.Set("Authorization", "Bearer "+token)
	} else if cred != nil {
		request.SetBasicAuth(cred.Username, cred.Password)
	}
	response, err := httpClient.Do(request)
	if err != nil {
		return nil, err
	}
	_ = response.Body.Close()
	return response, nil
}

// fetchToken answers a "Bearer realm=...,service=...,scope=..." challenge. An empty token with
// no error means the token service refused the credential.
func fetchToken(ctx context.Context, httpClient *http.Client, scheme, challenge string, ref Reference, cred *Credential) (string, error) {
	params := map[string]string{}
	for _, part := range strings.Split(challenge[len("bearer "):], ",") {
		key, value, ok := strings.Cut(strings.TrimSpace(part), "=")
		if ok {
			params[strings.ToLower(key)] = strings.Trim(value, `"`)
		}
	}
	realm := params["realm"]
	if realm == "" {
		return "", fmt.Errorf("registry token challenge has no realm")
	}
	if !trustedRealm(realm, scheme, ref) {
		return "", fmt.Errorf("registry token service %q is not trusted for %s; not contacted", realm, ref.Registry)
	}
	query := url.Values{}
	if service := params["service"]; service != "" {
		query.Set("service", service)
	}
	scope := params["scope"]
	if scope == "" {
		scope = "repository:" + ref.Repository + ":pull"
	}
	query.Set("scope", scope)
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, realm+"?"+query.Encode(), nil)
	if err != nil {
		return "", err
	}
	if cred != nil {
		request.SetBasicAuth(cred.Username, cred.Password)
	}
	response, err := httpClient.Do(request)
	if err != nil {
		return "", err
	}
	defer response.Body.Close()
	if response.StatusCode == http.StatusUnauthorized || response.StatusCode == http.StatusForbidden {
		return "", nil
	}
	if response.StatusCode != http.StatusOK {
		return "", fmt.Errorf("registry token service answered HTTP %d", response.StatusCode)
	}
	var body struct {
		Token       string `json:"token"`
		AccessToken string `json:"access_token"`
	}
	if err := json.NewDecoder(response.Body).Decode(&body); err != nil {
		return "", fmt.Errorf("registry token response: %w", err)
	}
	if body.Token != "" {
		return body.Token, nil
	}
	return body.AccessToken, nil
}
