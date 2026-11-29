//! Azure OpenAI endpoint quirks — the URL shape and the auth style of the
//! `{resource}.openai.azure.com` family.
//!
//! Azure speaks the OpenAI Chat Completions dialect, but the endpoint shape is
//! its own (design: `phimint/notes/competitor-improve/B-llm-provider.md`
//! §3.0 — endpoint profile, no new protocol module):
//!
//! - URL: `…/openai/deployments/{deployment}/chat/completions?api-version=…` —
//!   the **deployment name is not the model name**. The deployment rides in
//!   the `base_url` path; the request body keeps the model name. The endpoint
//!   preset table maps the two explicitly (`endpoint_presets`), and the
//!   mock-wire tests pin the split.
//! - Auth: the `api-key` header, not `Authorization: Bearer`.
//! - Entra ID / OAuth is out of scope — api-key auth only.
//!
//! Behavior quirks live here in `model_registry`, never in the preset table
//! (which only maps name → endpoint). Experimental / not live-tested.

use super::registry::ModelRegistry;

/// Default `api-version` query value — the GA API. A `base_url` that already
/// carries `?api-version=…` wins (the escape hatch for preview versions).
pub const DEFAULT_API_VERSION: &str = "2024-06-01";

/// The header Azure authenticates with (instead of `Authorization: Bearer`).
pub const AUTH_HEADER: &str = "api-key";

/// Whether `base_url` names an Azure OpenAI endpoint.
///
/// The trigger is the documented URL shape — the deployment path segment
/// (`…/openai/deployments/{deployment}`), host-agnostic so Azure Stack and
/// sovereign clouds (other hosts) work too, and so the shape can be exercised
/// against a local mock. A half-written `…/openai/deployments` (no name)
/// counts as well: [`chat_url`] then reports what is missing instead of
/// silently building a wrong path. The well-known host
/// (`*.openai.azure.com`) alone also counts, for the same loud failure.
pub fn is_azure_endpoint(base_url: &str) -> bool {
    deployments_marker(base_url).is_some()
        || ModelRegistry::domain_matches(base_url, "openai.azure.com")
}

/// The chat-completions URL for an Azure endpoint:
/// `{base}/chat/completions` plus `?api-version=…` — [`DEFAULT_API_VERSION`]
/// unless the base_url already supplies one (then it is kept verbatim, and any
/// other query it carries rides along).
///
/// The deployment name is taken from the base_url path and never touched: it
/// is the URL's identity, not the body's model. Errors when the deployment
/// segment is missing — the one thing this function cannot invent.
pub fn chat_url(base_url: &str) -> Result<String, String> {
    let (head, query) = split_query(base_url);
    let head = head.trim_end_matches('/');
    if deployment_in(base_url).is_none() {
        return Err(format!(
            "Azure endpoint needs a deployment in the base_url path, like \
             https://{{resource}}.openai.azure.com/openai/deployments/{{deployment}} — got {base_url}"
        ));
    }
    let mut url = format!("{head}/chat/completions");
    match query {
        Some(q) if q.contains("api-version=") => {
            url.push('?');
            url.push_str(q);
        }
        Some(q) => {
            url.push('?');
            url.push_str(q);
            url.push_str("&api-version=");
            url.push_str(DEFAULT_API_VERSION);
        }
        None => {
            url.push_str("?api-version=");
            url.push_str(DEFAULT_API_VERSION);
        }
    }
    Ok(url)
}

/// The deployment name the base_url path pins (`…/openai/deployments/{name}`)
/// — the URL slot that is deliberately NOT the model name. `None` when the
/// path carries no (named) deployment segment.
pub fn deployment_in(base_url: &str) -> Option<&str> {
    let path = path_of(base_url);
    let idx = deployments_marker(base_url)? + "/openai/deployments".len();
    let rest = path[idx..].strip_prefix('/')?;
    let name = rest.split('/').next().unwrap_or("");
    let name = name.split('?').next().unwrap_or("");
    (!name.is_empty()).then_some(name)
}

/// Index of the `/openai/deployments` path segment (boundary-checked — not a
/// prefix of `/openai/deployments-backup`), wherever it sits in the path.
fn deployments_marker(url: &str) -> Option<usize> {
    let path = path_of(url);
    let idx = path.find("/openai/deployments")?;
    let after = &path[idx + "/openai/deployments".len()..];
    (after.is_empty() || after.starts_with('/') || after.starts_with('?')).then_some(idx)
}

fn path_of(base_url: &str) -> &str {
    match base_url.find("://") {
        Some(i) => match base_url[i + 3..].find('/') {
            Some(j) => &base_url[i + 3 + j..],
            None => "",
        },
        None => base_url,
    }
}

fn split_query(base_url: &str) -> (&str, Option<&str>) {
    match base_url.split_once('?') {
        Some((head, query)) => (head, Some(query)),
        None => (base_url, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AZURE: &str = "https://res.openai.azure.com/openai/deployments/my-deploy";

    /// protects: the URL construction spells Azure's full shape — the
    /// deployment from the base_url path lands in the URL slot, the
    /// `api-version` query is appended, and nothing resembling `/v1` or
    /// `chat/completions` gets doubled. fails_when: the deployment is
    /// substituted from anything else, the version is dropped, or the path is
    /// mangled. no_claim: what Azure does with the URL.
    #[test]
    fn chat_url_spells_the_azure_shape() {
        assert_eq!(
            chat_url(AZURE).unwrap(),
            "https://res.openai.azure.com/openai/deployments/my-deploy/chat/completions\
             ?api-version=2024-06-01"
        );
        // Trailing slash is a spelling difference, not another endpoint.
        assert_eq!(
            chat_url("https://res.openai.azure.com/openai/deployments/my-deploy/").unwrap(),
            "https://res.openai.azure.com/openai/deployments/my-deploy/chat/completions\
             ?api-version=2024-06-01"
        );
    }

    /// protects: a hand-written base_url can override `api-version` (the
    /// escape hatch for preview versions) and keeps any other query intact.
    /// fails_when: the user's version is silently replaced or the query is
    /// dropped.
    #[test]
    fn a_base_url_supplied_api_version_wins() {
        assert_eq!(
            chat_url(
                "https://res.openai.azure.com/openai/deployments/d?api-version=2025-01-01-preview"
            )
            .unwrap(),
            "https://res.openai.azure.com/openai/deployments/d/chat/completions\
             ?api-version=2025-01-01-preview"
        );
        assert_eq!(
            chat_url("https://res.openai.azure.com/openai/deployments/d?foo=1").unwrap(),
            "https://res.openai.azure.com/openai/deployments/d/chat/completions\
             ?foo=1&api-version=2024-06-01"
        );
    }

    /// protects: the deployment name is read from the URL path only — the one
    /// place it lives — and a bare Azure host without the deployment path
    /// fails loudly instead of building a wrong URL. fails_when: the
    /// deployment is fabricated or the missing shape is swallowed.
    #[test]
    fn deployment_comes_from_the_path_and_the_missing_shape_fails() {
        assert_eq!(deployment_in(AZURE), Some("my-deploy"));
        assert_eq!(
            deployment_in("https://res.openai.azure.com/openai/deployments/gpt-4o-deploy/v1"),
            Some("gpt-4o-deploy")
        );
        assert_eq!(deployment_in("https://res.openai.azure.com"), None);
        let err = chat_url("https://res.openai.azure.com").unwrap_err();
        assert!(err.contains("openai/deployments"), "names the shape: {err}");
    }

    /// protects: detection is the deployment path shape (mock hosts included)
    /// or the well-known Azure host — and a plain OpenAI-compatible endpoint is
    /// never mistaken for Azure. fails_when: a standard endpoint flips to the
    /// api-key header, or a mock-shaped Azure endpoint is missed.
    #[test]
    fn detection_covers_the_shape_and_the_host() {
        assert!(is_azure_endpoint(AZURE));
        assert!(is_azure_endpoint("http://127.0.0.1:9/openai/deployments/x"));
        // A half-written shape still routes to the Azure branch — so
        // `chat_url` can name what is missing instead of mangling the path.
        assert!(is_azure_endpoint("http://127.0.0.1:9/openai/deployments"));
        assert!(is_azure_endpoint("https://res.openai.azure.com"));
        assert!(!is_azure_endpoint("https://api.openai.com/v1"));
        assert!(!is_azure_endpoint(
            "https://x.example.com/openai/deployments-backup"
        ));
        assert!(!is_azure_endpoint(
            "https://notopenai.azure.com.example.com/v1"
        ));
    }
}
