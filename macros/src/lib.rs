// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Proc macros for [marlene](https://docs.rs/marlene): `#[tool]` and `#[skill]`
//! turn an async function into a `Tool` or a `Skill`. Use them through
//! `marlene` (`#[marlene::tool]`, `#[marlene::skill]`), which re-exports them
//! behind its default feature `macros`.

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as Tokens};
use quote::{format_ident, quote, quote_spanned};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    Attribute, Error, Expr, FnArg, GenericArgument, Ident, ItemFn, LitStr, Pat, PathArguments,
    ReturnType, Token, Type, parenthesized, parse_macro_input,
};

/// Make an `async fn(args...) -> Result<T, ToolError>` a `marlene::Tool`.
///
/// The function becomes a unit struct of the same name that implements `Tool`
/// (its body stays callable as `<name>::invoke(args...)`). Name: the function
/// name, or `name = "..."`. Description: `description = "..."`, else the
/// function's doc comment. The input schema is generated from the arguments
/// (their types derive `Deserialize` and `JsonSchema`; doc comments on the
/// arguments become descriptions); input that does not fit is
/// `ToolError::InvalidInput` and the function does not run. `T` derives
/// `Serialize`.
#[proc_macro_attribute]
pub fn tool(attr: TokenStream, item: TokenStream) -> TokenStream {
    let attrs = parse_macro_input!(attr as Attrs);
    let func = parse_macro_input!(item as ItemFn);
    expand_or_explain(Kind::Tool, attrs, func)
}

/// Make an `async fn(ctx: &SkillCtx<'_>, args...) -> Result<T, ToolError>` a
/// `marlene::Skill`.
///
/// As [`macro@tool`], and: the first argument is the skill's `&SkillCtx`;
/// `tools(...)` and `skills(...)` list the tools and sub-skills it may call
/// (expressions, each evaluated when needed: sub-skills once per process, so
/// they must be `'static`). The output schema is generated from `T` (which
/// derives `JsonSchema` too) and the runtime checks every output against it.
#[proc_macro_attribute]
pub fn skill(attr: TokenStream, item: TokenStream) -> TokenStream {
    let attrs = parse_macro_input!(attr as Attrs);
    let func = parse_macro_input!(item as ItemFn);
    expand_or_explain(Kind::Skill, attrs, func)
}

/// The expansion, or the error next to the function as written (without doc
/// comments on its arguments), so the error is the only one reported.
fn expand_or_explain(kind: Kind, attrs: Attrs, func: ItemFn) -> TokenStream {
    match expand(kind, attrs, func.clone()) {
        Ok(tokens) => tokens.into(),
        Err(e) => {
            let mut func = func;
            for arg in &mut func.sig.inputs {
                if let FnArg::Typed(arg) = arg {
                    arg.attrs.retain(|a| !a.path().is_ident("doc"));
                }
            }
            let error = e.into_compile_error();
            quote! { #error #[allow(dead_code)] #func }.into()
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Tool,
    Skill,
}

impl Kind {
    fn attr(self) -> &'static str {
        match self {
            Kind::Tool => "#[tool]",
            Kind::Skill => "#[skill]",
        }
    }
}

/// `name = "..."`, `description = "..."`, `tools(...)`, `skills(...)`.
#[derive(Default)]
struct Attrs {
    name: Option<LitStr>,
    description: Option<LitStr>,
    tools: Vec<Expr>,
    skills: Vec<Expr>,
    lists: Vec<Ident>,
}

impl Parse for Attrs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut attrs = Attrs::default();
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "name" | "description" => {
                    input.parse::<Token![=]>()?;
                    let value: LitStr = input.parse()?;
                    let slot = match key == "name" {
                        true => &mut attrs.name,
                        false => &mut attrs.description,
                    };
                    if slot.replace(value).is_some() {
                        return Err(Error::new(key.span(), format!("`{key}` is given twice")));
                    }
                }
                "tools" | "skills" => {
                    let content;
                    parenthesized!(content in input);
                    let items = Punctuated::<Expr, Token![,]>::parse_terminated(&content)?;
                    match key == "tools" {
                        true => attrs.tools.extend(items),
                        false => attrs.skills.extend(items),
                    }
                    attrs.lists.push(key);
                }
                _ => {
                    return Err(Error::new(
                        key.span(),
                        format!(
                            "unknown argument `{key}`; expected `name`, `description`, `tools` or `skills`"
                        ),
                    ));
                }
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(attrs)
    }
}

/// The text of the `#[doc]` attributes in `attrs`, lines trimmed.
fn doc_text(attrs: &[Attribute]) -> String {
    let lines: Vec<String> = attrs
        .iter()
        .filter(|a| a.path().is_ident("doc"))
        .filter_map(|a| match &a.meta {
            syn::Meta::NameValue(nv) => match &nv.value {
                Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Str(s),
                    ..
                }) => Some(s.value().trim().to_string()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    lines.join("\n").trim().to_string()
}

/// `T` of a `Result<T, E>` return type.
fn ok_type(output: &ReturnType, kind: Kind) -> syn::Result<&Type> {
    let wrong = |span: Span| {
        Error::new(
            span,
            format!(
                "{} functions must return `Result<T, ToolError>`",
                kind.attr()
            ),
        )
    };
    let ReturnType::Type(_, ty) = output else {
        return Err(wrong(output.span()));
    };
    let Type::Path(path) = ty.as_ref() else {
        return Err(wrong(ty.span()));
    };
    let last = path.path.segments.last().ok_or_else(|| wrong(ty.span()))?;
    if last.ident != "Result" {
        return Err(wrong(ty.span()));
    }
    match &last.arguments {
        PathArguments::AngleBracketed(args) => match args.args.first() {
            Some(GenericArgument::Type(t)) => Ok(t),
            _ => Err(wrong(ty.span())),
        },
        _ => Err(wrong(ty.span())),
    }
}

fn expand(kind: Kind, attrs: Attrs, func: ItemFn) -> syn::Result<Tokens> {
    let sig = &func.sig;
    let what = kind.attr();
    if sig.asyncness.is_none() {
        return Err(Error::new(
            sig.fn_token.span,
            format!("{what} needs an `async fn`"),
        ));
    }
    if !sig.generics.params.is_empty() || sig.generics.where_clause.is_some() {
        return Err(Error::new(
            sig.generics.span(),
            format!("{what} functions cannot be generic"),
        ));
    }
    if kind == Kind::Tool
        && let Some(list) = attrs.lists.first()
    {
        return Err(Error::new(
            list.span(),
            format!("`{list}` is only for #[skill]"),
        ));
    }
    let ok = ok_type(&sig.output, kind)?;
    let ident = &sig.ident;
    let vis = &func.vis;
    let name = attrs
        .name
        .map(|n| n.value())
        .unwrap_or_else(|| ident.to_string().trim_start_matches("r#").to_string());
    let description = match attrs.description {
        Some(d) => d.value(),
        None => doc_text(&func.attrs),
    };
    if description.is_empty() {
        return Err(Error::new(
            ident.span(),
            format!("{what} needs `description = \"...\"` or a doc comment"),
        ));
    }

    let mut inputs = sig.inputs.iter();
    if let Some(FnArg::Receiver(r)) = sig.inputs.first() {
        return Err(Error::new(
            r.span(),
            format!("{what} functions cannot take `self`"),
        ));
    }
    let ctx = match kind {
        Kind::Tool => None,
        Kind::Skill => match inputs.next() {
            Some(FnArg::Typed(ctx)) => Some(ctx),
            _ => {
                return Err(Error::new(
                    sig.paren_token.span.join(),
                    "#[skill] functions take `ctx: &SkillCtx<'_>` as their first argument",
                ));
            }
        },
    };

    // The arguments after the context: one field each of the args struct.
    let mut fields = Vec::new();
    let mut names = Vec::new();
    let mut params = Vec::new();
    for arg in inputs {
        let FnArg::Typed(arg) = arg else {
            unreachable!("only the first argument can be a receiver")
        };
        let Pat::Ident(pat) = arg.pat.as_ref() else {
            return Err(Error::new(
                arg.pat.span(),
                format!("{what} arguments must be plain names (`name: Type`)"),
            ));
        };
        let field = &pat.ident;
        let ty = &arg.ty;
        let (docs, rest): (Vec<_>, Vec<_>) = arg
            .attrs
            .iter()
            .cloned()
            .partition(|a| a.path().is_ident("doc"));
        fields.push(quote! { #(#docs)* #field: #ty });
        names.push(field.clone());
        let mut param = arg.clone();
        param.attrs = rest;
        params.push(param);
    }

    let (docs, other): (Vec<_>, Vec<_>) = func
        .attrs
        .iter()
        .cloned()
        .partition(|a| a.path().is_ident("doc"));
    let body = &func.block;
    let output = &sig.output;
    let ctx_param = ctx.map(|c| quote! { #c, });
    let ctx_arg = ctx.map(|_| quote! { ctx, });
    let args = format_ident!("__{}Args", name_camel(&ident.to_string()));
    let m = quote! { ::marlene };
    let p = quote! { ::marlene::__private };
    let serde_crate = LitStr::new("::marlene::__private::serde", Span::call_site());
    let schemars_crate = LitStr::new("::marlene::__private::schemars", Span::call_site());

    let bind = match names.is_empty() {
        true => quote! { _ },
        false => quote! { args },
    };
    let call = quote_spanned! {sig.output.span()=>
        let #bind: #args = #p::parse_input(input)?;
        let output = Self::invoke(#ctx_arg #(args.#names),*).await?;
        #p::to_output(output)
    };
    let imp = match kind {
        Kind::Tool => quote! {
            #[#p::async_trait]
            impl #m::Tool for #ident {
                fn spec(&self) -> #m::ToolSpec {
                    #m::ToolSpec {
                        name: #name.into(),
                        description: #description.into(),
                        input_schema: #p::schema_for::<#args>(),
                    }
                }
                async fn call(&self, input: #p::Value) -> ::core::result::Result<#p::Value, #m::ToolError> {
                    #call
                }
            }
        },
        Kind::Skill => {
            let tools = &attrs.tools;
            let skills = &attrs.skills;
            let tools_fn = (!tools.is_empty()).then(|| {
                quote! {
                    fn tools(&self) -> ::std::vec::Vec<::std::boxed::Box<dyn #m::Tool>> {
                        ::std::vec![#(::std::boxed::Box::new(#tools) as ::std::boxed::Box<dyn #m::Tool>),*]
                    }
                }
            });
            let skills_fn = (!skills.is_empty()).then(|| {
                quote! {
                    fn skills(&self) -> ::std::vec::Vec<&dyn #m::Skill> {
                        static SKILLS: #p::LazyLock<::std::vec::Vec<::std::boxed::Box<dyn #m::Skill>>> =
                            #p::LazyLock::new(|| ::std::vec![
                                #(::std::boxed::Box::new(#skills) as ::std::boxed::Box<dyn #m::Skill>),*
                            ]);
                        SKILLS.iter().map(|s| s.as_ref()).collect()
                    }
                }
            });
            quote! {
                #[#p::async_trait]
                impl #m::Skill for #ident {
                    fn name(&self) -> &str {
                        #name
                    }
                    fn description(&self) -> &str {
                        #description
                    }
                    fn input_schema(&self) -> #p::Value {
                        #p::schema_for::<#args>()
                    }
                    fn output_schema(&self) -> ::core::option::Option<#p::Value> {
                        ::core::option::Option::Some(#p::schema_for::<#ok>())
                    }
                    #tools_fn
                    #skills_fn
                    async fn run(
                        &self,
                        input: #p::Value,
                        ctx: &#m::SkillCtx<'_>,
                    ) -> ::core::result::Result<#p::Value, #m::ToolError> {
                        #call
                    }
                }
            }
        }
    };

    Ok(quote! {
        #(#docs)*
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, Default)]
        #vis struct #ident;

        impl #ident {
            /// The function as written.
            #(#other)*
            #vis async fn invoke(#ctx_param #(#params),*) #output #body
        }

        const _: () = {
            #[derive(#p::serde::Deserialize, #p::schemars::JsonSchema)]
            #[serde(crate = #serde_crate)]
            #[schemars(crate = #schemars_crate)]
            #[allow(non_camel_case_types)]
            struct #args {
                #(#fields),*
            }

            #imp
        };
    })
}

/// `snake_name` as `SnakeName`, for the generated args struct.
fn name_camel(name: &str) -> String {
    name.trim_start_matches("r#")
        .split('_')
        .map(|part| {
            let mut chars = part.chars();
            chars.next().map_or_else(String::new, |c| {
                c.to_uppercase().chain(chars).collect::<String>()
            })
        })
        .collect()
}
