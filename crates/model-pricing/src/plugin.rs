// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Built-in model pricing plugin component module.

use std::future::Future;
use std::pin::Pin;

use serde_json::Value;
use serde_json::{Map, Value as Json};

use crate::{
    PricingConfig, PricingResolver, reset_active_pricing_resolver, set_active_pricing_resolver,
};
use nemo_relay_plugin::component::{
    ConfigDiagnostic, DiagnosticLevel, Plugin, PluginComponentSpec, PluginError,
    PluginRegistration, PluginRegistrationContext, Result,
};

/// Plugin kind used by the model pricing component.
pub const PRICING_PLUGIN_KIND: &str = "pricing";

/// Diagnostic code for a model pricing configuration that cannot be used.
///
/// Validation reports it as an error. Activation reports it as a warning and disables model
/// pricing, so plugin hosts must not stop on this validation error.
pub const INVALID_PRICING_CONFIG_CODE: &str = "pricing.invalid_config";

/// Built-in model pricing component.
pub struct PricingPlugin;

impl Plugin for PricingPlugin {
    fn plugin_kind(&self) -> &str {
        PricingPlugin::plugin_kind(self)
    }

    fn allows_multiple_components(&self) -> bool {
        PricingPlugin::allows_multiple_components(self)
    }

    fn validate(&self, plugin_config: &Map<String, Json>) -> Vec<ConfigDiagnostic> {
        PricingPlugin::validate(self, plugin_config)
    }

    fn register<'a>(
        &'a self,
        plugin_config: &Map<String, Json>,
        ctx: &'a mut dyn PluginRegistrationContext,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        let plugin_config = plugin_config.clone();
        Box::pin(async move {
            // Pricing only adds cost estimates, so a bad config must not stop the runtime.
            let resolver = match resolver_from_plugin_config(plugin_config) {
                Ok(resolver) => {
                    log::info!(
                        target: "nemo_relay.plugin",
                        event = "plugin_resource_validation_completed",
                        plugin_kind = PRICING_PLUGIN_KIND,
                        resource_count = 0;
                        "Plugin resource validation completed"
                    );
                    resolver
                }
                Err(message) => {
                    log::error!(
                        target: "nemo_relay.plugin",
                        event = "model_pricing_disabled",
                        plugin_kind = PRICING_PLUGIN_KIND;
                        "Model pricing is disabled: {message}"
                    );
                    ctx.record_activation_diagnostic(ConfigDiagnostic {
                        level: DiagnosticLevel::Warning,
                        code: INVALID_PRICING_CONFIG_CODE.into(),
                        component: Some(PRICING_PLUGIN_KIND.into()),
                        field: None,
                        message: format!("{message}; model pricing is disabled"),
                    });
                    PricingResolver::default()
                }
            };
            set_active_pricing_resolver(resolver)
                .map_err(|error| PluginError::RegistrationFailed(error.to_string()))?;
            ctx.add_registration(PluginRegistration::new(
                "plugin",
                ctx.qualify_name("pricing"),
                Box::new(|| {
                    reset_active_pricing_resolver()
                        .map_err(|error| PluginError::RegistrationFailed(error.to_string()))
                }),
            ));
            Ok(())
        })
    }
}

impl PricingPlugin {
    /// Component behavior independent of a concrete runtime host.
    pub fn plugin_kind(&self) -> &str {
        PRICING_PLUGIN_KIND
    }
    /// Component behavior independent of a concrete runtime host.
    pub fn allows_multiple_components(&self) -> bool {
        false
    }
    /// Component behavior independent of a concrete runtime host.
    pub fn validate(&self, plugin_config: &Map<String, Json>) -> Vec<ConfigDiagnostic> {
        match resolver_from_plugin_config(plugin_config.clone()) {
            Ok(_) => vec![],
            Err(message) => vec![ConfigDiagnostic {
                level: DiagnosticLevel::Error,
                code: INVALID_PRICING_CONFIG_CODE.into(),
                component: Some(PRICING_PLUGIN_KIND.into()),
                field: None,
                message,
            }],
        }
    }
}

fn resolver_from_plugin_config(
    plugin_config: Map<String, Json>,
) -> std::result::Result<PricingResolver, String> {
    serde_json::from_value::<PricingConfig>(Json::Object(plugin_config))
        .map_err(|error| error.to_string())
        .and_then(|config| PricingResolver::from_config(&config).map_err(|error| error.to_string()))
        .map_err(|error| format!("invalid model pricing config: {error}"))
}

/// Ensure a pricing component exists in the configured component list.
pub fn ensure_pricing_component(components: &mut Vec<PluginComponentSpec>) -> Result<usize> {
    if let Some(index) = components
        .iter()
        .position(|component| component.kind == PRICING_PLUGIN_KIND)
    {
        return Ok(index);
    }
    let mut component = PluginComponentSpec::new(PRICING_PLUGIN_KIND);
    store_pricing_config(&mut component, &PricingConfig::default())?;
    components.push(component);
    Ok(components.len() - 1)
}

/// Parse one pricing component's configuration.
pub fn pricing_config_from_component(component: &PluginComponentSpec) -> Result<PricingConfig> {
    serde_json::from_value(Value::Object(component.config.clone())).map_err(|error| {
        PluginError::InvalidConfig(format!("invalid model pricing config: {error}"))
    })
}

/// Store typed pricing configuration on a component.
pub fn store_pricing_config(
    component: &mut PluginComponentSpec,
    config: &PricingConfig,
) -> Result<()> {
    let value = serde_json::to_value(config).map_err(|error| {
        PluginError::InvalidConfig(format!("could not serialize model pricing config: {error}"))
    })?;
    let Value::Object(object) = value else {
        return Err(PluginError::InvalidConfig(
            "could not serialize model pricing config as an object".into(),
        ));
    };
    component.config = object;
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/component_config_tests.rs"]
mod component_config_tests;
